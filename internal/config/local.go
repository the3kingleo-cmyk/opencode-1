package config

import (
	"context"
	"fmt"
	"net"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/opencode-ai/opencode/internal/llm/models"
	"github.com/opencode-ai/opencode/internal/logging"
	"github.com/spf13/viper"
)

// State of the "local" provider, filled in by setupLocalProvider.
var (
	localDefaultsSet bool
	localSettings    *models.LocalSettings
	localDiscovered  map[string]models.LocalModelInfo
	localDiscoverErr error
	localApplied     = map[string]bool{}
)

func envInt64(name string) int64 {
	v := strings.TrimSpace(os.Getenv(name))
	if v == "" {
		return 0
	}
	n, err := strconv.ParseInt(v, 10, 64)
	if err != nil || n < 0 {
		logging.Warn("ignoring invalid number in environment variable", "name", name, "value", v)
		return 0
	}
	return n
}

func envBool(name string) (val bool, set bool) {
	v := strings.ToLower(strings.TrimSpace(os.Getenv(name)))
	switch v {
	case "1", "true", "yes", "on":
		return true, true
	case "0", "false", "no", "off":
		return false, true
	}
	return false, false
}

// resolveLocalSettings gathers the local-server settings from environment
// variables and the config file. Environment wins over the file.
//
//	LOCAL_ENDPOINT / OLLAMA_HOST   server address (http://host:port[/v1])
//	LOCAL_MODEL                    model name to use (manual entry)
//	LOCAL_API_KEY                  API key if the server needs one
//	LOCAL_CONTEXT_WINDOW           context size in tokens
//	LOCAL_MAX_TOKENS               max reply tokens
//	LOCAL_TOOLS=false              never send tool definitions
func resolveLocalSettings() (models.LocalSettings, string, bool) {
	var s models.LocalSettings
	endpoint := os.Getenv("LOCAL_ENDPOINT")
	if endpoint == "" {
		endpoint = viper.GetString("providers.local.baseURL")
	}
	if endpoint == "" {
		if h := os.Getenv("OLLAMA_HOST"); h != "" {
			endpoint = h
			if !strings.Contains(h, "://") {
				if _, _, err := net.SplitHostPort(h); err != nil {
					endpoint = net.JoinHostPort(strings.Trim(h, "[]"), "11434")
				}
			}
		}
	}
	if endpoint == "" {
		return s, "", false
	}
	base, err := models.NormalizeLocalBaseURL(endpoint)
	if err != nil {
		logging.Warn("ignoring local endpoint", "error", err)
		localDiscoverErr = err
		return s, "", false
	}
	s.BaseURL = base
	s.APIKey = os.Getenv("LOCAL_API_KEY")
	if s.APIKey == "" {
		s.APIKey = viper.GetString("providers.local.apiKey")
	}
	if s.APIKey == "" {
		s.APIKey = "dummy" // OpenAI client needs a non-empty key; local servers ignore it
	}
	s.ContextWindow = envInt64("LOCAL_CONTEXT_WINDOW")
	if s.ContextWindow == 0 {
		s.ContextWindow = viper.GetInt64("providers.local.contextWindow")
	}
	s.MaxTokens = envInt64("LOCAL_MAX_TOKENS")
	if s.MaxTokens == 0 {
		s.MaxTokens = viper.GetInt64("providers.local.maxTokens")
	}
	s.DisableTools = viper.GetBool("providers.local.disableTools")
	s.DisableThinking = viper.GetBool("providers.local.disableThinking")
	s.NoOllamaNumCtx = viper.GetBool("providers.local.noOllamaNumCtx")
	s.Models = parseLocalModelOverrides(viper.Get("providers.local.models"))
	if v, ok := envBool("LOCAL_TOOLS"); ok {
		s.DisableTools = !v
	}
	model := strings.TrimSpace(os.Getenv("LOCAL_MODEL"))
	if model == "" {
		model = strings.TrimSpace(viper.GetString("providers.local.model"))
	}
	return s, strings.TrimPrefix(model, models.LocalModelPrefix), true
}

// setupLocalProvider configures the "local" provider when the user asked for
// one. It never blocks for long and never fails startup: if the server cannot
// be reached the reason is remembered and reported when a request is made.
func setupLocalProvider() {
	s, wantedModel, ok := resolveLocalSettings()
	if !ok {
		return
	}
	localSettings = &s
	viper.Set("providers.local.baseURL", s.BaseURL)
	viper.SetDefault("providers.local.apiKey", s.APIKey)
	if viper.GetString("providers.local.apiKey") == "" {
		viper.Set("providers.local.apiKey", s.APIKey)
	}

	infos, err := models.DiscoverLocalModels(context.Background(), s)
	localDiscoverErr = err
	localDiscovered = map[string]models.LocalModelInfo{}
	if err != nil {
		logging.Warn("local model server not reachable at startup", "error", err)
	}
	for _, info := range infos {
		localDiscovered[info.ID] = info
		registerLocal(info, s, false)
	}
	if wantedModel != "" {
		info := localDiscovered[wantedModel]
		info.ID = wantedModel
		registerLocal(info, s, true)
	}

	// Pick the default model for every agent unless the user chose one.
	chosen := wantedModel
	if chosen == "" && len(infos) > 0 {
		chosen = infos[0].ID
	}
	if chosen == "" {
		return
	}
	if chosen != wantedModel {
		info := localDiscovered[chosen]
		info.ID = chosen
		registerLocal(info, s, true)
	}
	id := models.LocalModelPrefix + chosen
	for _, a := range []string{"coder", "summarizer", "task", "title"} {
		viper.SetDefault("agents."+a+".model", id)
	}
	localDefaultsSet = true
}

// ensureLocalModel registers a "local.<name>" model that is not known yet
// (manual model entry), so any model served by the local server can be used
// by writing its name in the config, even when discovery failed.
func ensureLocalModel(id models.ModelID) {
	if !models.IsLocalModelID(id) || localSettings == nil {
		return
	}
	name := strings.TrimPrefix(string(id), models.LocalModelPrefix)
	if name == "" || localApplied[name] {
		return
	}
	info := localDiscovered[name]
	info.ID = name
	registerLocal(info, *localSettings, true)
}

// registerLocal applies per-model settings and, for Ollama, makes sure the
// requested context size is really used by the server.
func registerLocal(info models.LocalModelInfo, s models.LocalSettings, apply bool) {
	ms := s.ForModel(info.ID)
	if apply {
		localApplied[info.ID] = true
	}
	if apply && ms.ContextWindow > 0 && !s.NoOllamaNumCtx {
		ctx, cancel := context.WithTimeout(context.Background(), 150*time.Second)
		apiName, err := models.EnsureOllamaContextModel(ctx, ms, info.ID, ms.ContextWindow, info.MaxContext)
		cancel()
		if err != nil {
			logging.Warn("could not apply context size to the Ollama model", "model", info.ID, "error", err)
		}
		info.APIName = apiName
		if info.MaxContext > 0 && ms.ContextWindow > info.MaxContext {
			ms.ContextWindow = info.MaxContext
		}
	}
	models.RegisterLocalModel(models.NewLocalModel(info, ms))
}

// parseLocalModelOverrides reads providers.local.models (a JSON array).
// An array is used instead of a map because model names contain dots and
// colons, which viper would treat as key separators.
func parseLocalModelOverrides(raw any) map[string]models.LocalModelOverride {
	list, ok := raw.([]any)
	if !ok {
		return nil
	}
	out := map[string]models.LocalModelOverride{}
	for _, item := range list {
		m, ok := item.(map[string]any)
		if !ok {
			continue
		}
		low := map[string]any{}
		for k, v := range m {
			low[strings.ToLower(k)] = v
		}
		id, _ := low["id"].(string)
		if id == "" {
			id, _ = low["name"].(string)
		}
		id = strings.TrimPrefix(strings.TrimSpace(id), models.LocalModelPrefix)
		if id == "" {
			continue
		}
		num := func(key string) int64 {
			switch v := low[key].(type) {
			case float64:
				return int64(v)
			case int:
				return int64(v)
			case int64:
				return v
			}
			return 0
		}
		o := models.LocalModelOverride{ContextWindow: num("contextwindow"), MaxTokens: num("maxtokens")}
		if b, ok := low["disabletools"].(bool); ok {
			o.DisableTools = &b
		}
		out[strings.ToLower(id)] = o
	}
	return out
}

// normalizeLocalModelID lets people write a bare server model name
// ("qwen3:27b") in the agent config when a local server is configured and the
// name is not a built-in model.
func normalizeLocalModelID(id models.ModelID) (models.ModelID, bool) {
	if localSettings == nil || id == "" || models.IsLocalModelID(id) {
		return id, false
	}
	if _, ok := models.SupportedModels[id]; ok {
		return id, false
	}
	return models.ModelID(models.LocalModelPrefix + string(id)), true
}

func localUnavailableReason() string {
	switch {
	case localSettings == nil:
		return "no local server configured. Set LOCAL_ENDPOINT (for example http://127.0.0.1:11434/v1) or OLLAMA_HOST"
	case localDiscoverErr != nil:
		return localDiscoverErr.Error()
	}
	return fmt.Sprintf("the server at %s does not list this model", localSettings.BaseURL)
}

// LocalProviderSettings returns the active local-server settings, if any.
func LocalProviderSettings() (models.LocalSettings, bool) {
	if localSettings == nil {
		return models.LocalSettings{}, false
	}
	return *localSettings, true
}
