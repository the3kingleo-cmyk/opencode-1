package models

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode"
)

const (
	ProviderLocal ModelProvider = "local"

	// LocalModelPrefix is prepended to the server's model name to build the
	// opencode model ID, e.g. "local.qwen2.5:0.5b".
	LocalModelPrefix = "local."

	// DefaultLocalContextWindow is used when neither the user nor the server
	// told us the context size. It is deliberately conservative.
	DefaultLocalContextWindow int64 = 8192
	// DefaultOllamaContextWindow is Ollama's long-standing default num_ctx.
	DefaultOllamaContextWindow int64 = 4096

	// DefaultOllamaEndpoint is used when OLLAMA_HOST is set without LOCAL_ENDPOINT.
	DefaultOllamaEndpoint = "http://127.0.0.1:11434/v1"

	discoveryTimeout = 4 * time.Second
)

// LocalSettings describes how to reach an OpenAI-compatible local server
// (Ollama, llama.cpp, LM Studio, vLLM, ...).
type LocalSettings struct {
	BaseURL       string // normalized, ends with /v1
	APIKey        string
	ContextWindow int64 // 0 = auto-detect
	MaxTokens     int64 // 0 = default
	DisableTools  bool
	// DisableThinking asks reasoning models (Qwen3, DeepSeek-R1, ...) not to think.
	DisableThinking bool
	// NoOllamaNumCtx stops opencode from creating a derived Ollama model that
	// carries the requested num_ctx.
	NoOllamaNumCtx bool
	// Models holds per-model overrides, keyed by lower-case model name.
	Models map[string]LocalModelOverride
}

// LocalModelOverride is the per-model configuration (providers.local.models).
type LocalModelOverride struct {
	ContextWindow int64
	MaxTokens     int64
	DisableTools  *bool
}

// ForModel returns the settings with the per-model overrides applied.
func (s LocalSettings) ForModel(name string) LocalSettings {
	o, ok := s.Models[strings.ToLower(name)]
	if !ok {
		return s
	}
	if o.ContextWindow > 0 {
		s.ContextWindow = o.ContextWindow
	}
	if o.MaxTokens > 0 {
		s.MaxTokens = o.MaxTokens
	}
	if o.DisableTools != nil {
		s.DisableTools = *o.DisableTools
	}
	return s
}

// LocalModelInfo is what we learn about a model from the server.
type LocalModelInfo struct {
	ID string
	// APIName is the name sent to the server when it differs from ID
	// (a derived Ollama model that carries num_ctx).
	APIName string
	// ContextWindow is the size currently in effect (loaded), 0 if unknown.
	ContextWindow int64
	// MaxContext is the largest context the model supports, 0 if unknown.
	MaxContext int64
	// Tools is nil when unknown.
	Tools *bool
}

// NormalizeLocalBaseURL turns user input such as "localhost:11434",
// "http://host:11434" or "http://host:8080/v1/" into "http://host:port/v1".
// A very common cause of "cannot connect" was a missing /v1 suffix.
func NormalizeLocalBaseURL(raw string) (string, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return "", fmt.Errorf("empty local endpoint")
	}
	if !strings.Contains(raw, "://") {
		raw = "http://" + raw
	}
	u, err := url.Parse(raw)
	if err != nil {
		return "", fmt.Errorf("invalid local endpoint %q: %w", raw, err)
	}
	if u.Host == "" {
		return "", fmt.Errorf("invalid local endpoint %q: missing host", raw)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return "", fmt.Errorf("invalid local endpoint %q: scheme must be http or https", raw)
	}
	// 0.0.0.0 is a valid bind address (OLLAMA_HOST=0.0.0.0) but not a valid destination.
	if h := u.Hostname(); h == "0.0.0.0" || h == "::" {
		if p := u.Port(); p != "" {
			u.Host = net.JoinHostPort("127.0.0.1", p)
		} else {
			u.Host = "127.0.0.1"
		}
	}
	p := strings.TrimRight(u.Path, "/")
	switch {
	case p == "":
		p = "/v1"
	case strings.HasSuffix(p, "/chat/completions"):
		p = strings.TrimSuffix(p, "/chat/completions")
	case strings.HasSuffix(p, "/models"):
		p = strings.TrimSuffix(p, "/models")
	}
	u.Path = p
	u.RawQuery = ""
	u.Fragment = ""
	return u.String(), nil
}

// localOrigin returns scheme://host:port of the base URL; used for
// server-specific (non-OpenAI) endpoints such as Ollama's /api/show.
func localOrigin(baseURL string) string {
	u, err := url.Parse(baseURL)
	if err != nil {
		return ""
	}
	return u.Scheme + "://" + u.Host
}

// ExplainLocalError converts low-level network errors into advice a person
// at a terminal can act on.
func ExplainLocalError(baseURL string, err error) error {
	if err == nil {
		return nil
	}
	var netErr net.Error
	msg := err.Error()
	switch {
	case strings.Contains(msg, "connection refused"):
		return fmt.Errorf("cannot connect to the local model server at %s: connection refused. Is the server running? (for Ollama: `ollama serve`)", baseURL)
	case strings.Contains(msg, "no such host"):
		return fmt.Errorf("cannot connect to the local model server at %s: host name not found. Check LOCAL_ENDPOINT", baseURL)
	case strings.Contains(msg, "context deadline exceeded") || strings.Contains(msg, "i/o timeout") || (asNetErr(err, &netErr) && netErr.Timeout()):
		return fmt.Errorf("timed out talking to the local model server at %s. Is the address right and is a firewall in the way?", baseURL)
	case strings.Contains(msg, "server gave HTTP response to HTTPS client"):
		return fmt.Errorf("local model server at %s speaks plain http; use an http:// endpoint", baseURL)
	}
	return fmt.Errorf("cannot reach the local model server at %s: %w", baseURL, err)
}

func asNetErr(err error, target *net.Error) bool {
	for err != nil {
		if ne, ok := err.(net.Error); ok {
			*target = ne
			return true
		}
		u, ok := err.(interface{ Unwrap() error })
		if !ok {
			return false
		}
		err = u.Unwrap()
	}
	return false
}

func localHTTPClient(timeout time.Duration) *http.Client {
	return &http.Client{
		Timeout:   timeout,
		Transport: &http.Transport{Proxy: nil, DialContext: (&net.Dialer{Timeout: timeout}).DialContext},
	}
}

func localGet(ctx context.Context, client *http.Client, rawURL, apiKey string, out any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return err
	}
	if apiKey != "" && apiKey != "dummy" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	res, err := client.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		io.Copy(io.Discard, io.LimitReader(res.Body, 1<<16))
		return fmt.Errorf("%s returned HTTP %d", rawURL, res.StatusCode)
	}
	return json.NewDecoder(io.LimitReader(res.Body, 8<<20)).Decode(out)
}

func localPost(ctx context.Context, client *http.Client, rawURL string, body, out any) error {
	data, _ := json.Marshal(body)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, rawURL, bytes.NewReader(data))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := client.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		io.Copy(io.Discard, io.LimitReader(res.Body, 1<<16))
		return fmt.Errorf("%s returned HTTP %d", rawURL, res.StatusCode)
	}
	if out == nil {
		io.Copy(io.Discard, res.Body)
		return nil
	}
	return json.NewDecoder(io.LimitReader(res.Body, 8<<20)).Decode(out)
}

type openAIModelList struct {
	Data []struct {
		ID            string `json:"id"`
		MaxModelLen   int64  `json:"max_model_len"`  // vLLM
		ContextLength int64  `json:"context_length"` // some gateways
		Meta          struct {
			NCtxTrain int64 `json:"n_ctx_train"` // llama.cpp server
		} `json:"meta"`
	} `json:"data"`
}

// DiscoverLocalModels lists the models a local server offers and, where the
// server tells us, their context size and tool support. It never blocks for
// more than a few seconds and returns a human-readable error when the server
// cannot be reached.
func DiscoverLocalModels(ctx context.Context, s LocalSettings) ([]LocalModelInfo, error) {
	ctx, cancel := context.WithTimeout(ctx, 3*discoveryTimeout)
	defer cancel()
	client := localHTTPClient(discoveryTimeout)

	var list openAIModelList
	if err := localGet(ctx, client, s.BaseURL+"/models", s.APIKey, &list); err != nil {
		return nil, ExplainLocalError(s.BaseURL, err)
	}
	infos := make([]LocalModelInfo, 0, len(list.Data))
	for _, m := range list.Data {
		if m.ID == "" {
			continue
		}
		info := LocalModelInfo{ID: m.ID}
		info.MaxContext = max(m.MaxModelLen, m.ContextLength, m.Meta.NCtxTrain)
		if m.MaxModelLen > 0 { // vLLM serves exactly this window
			info.ContextWindow = m.MaxModelLen
		}
		infos = append(infos, info)
	}
	sort.SliceStable(infos, func(i, j int) bool { return infos[i].ID < infos[j].ID })
	origin := localOrigin(s.BaseURL)

	// LM Studio exposes loaded/max context at /api/v0/models.
	var lm localModelList
	if err := localGet(ctx, client, origin+"/api/v0/models", s.APIKey, &lm); err == nil {
		for i := range infos {
			for _, m := range lm.Data {
				if m.ID == infos[i].ID {
					if m.LoadedContextLength > 0 {
						infos[i].ContextWindow = m.LoadedContextLength
					}
					if m.MaxContextLength > 0 {
						infos[i].MaxContext = m.MaxContextLength
					}
				}
			}
		}
		// Drop embedding models etc.
		kept := infos[:0]
		for _, in := range infos {
			skip := false
			for _, m := range lm.Data {
				if m.ID == in.ID && m.Type != "" && m.Type != "llm" && m.Type != "vlm" {
					skip = true
				}
			}
			if !skip {
				kept = append(kept, in)
			}
		}
		infos = kept
	}

	// Ollama: /api/version identifies it; /api/show and /api/ps give context & tools.
	var ver struct {
		Version string `json:"version"`
	}
	if err := localGet(ctx, client, origin+"/api/version", "", &ver); err == nil && ver.Version != "" {
		loaded := ollamaLoadedContexts(ctx, client, origin)
		for i := range infos {
			if i >= 24 { // keep startup quick on servers with many models
				break
			}
			var show struct {
				ModelInfo    map[string]any `json:"model_info"`
				Capabilities []string       `json:"capabilities"`
			}
			if err := localPost(ctx, client, origin+"/api/show", map[string]string{"model": infos[i].ID}, &show); err != nil {
				continue
			}
			for k, v := range show.ModelInfo {
				if strings.HasSuffix(k, ".context_length") {
					if f, ok := v.(float64); ok {
						infos[i].MaxContext = int64(f)
					}
				}
			}
			if len(show.Capabilities) > 0 {
				has := false
				for _, c := range show.Capabilities {
					if c == "tools" {
						has = true
					}
				}
				infos[i].Tools = &has
			}
			if n := loaded[infos[i].ID]; n > 0 {
				infos[i].ContextWindow = n
			}
			if infos[i].ContextWindow == 0 {
				infos[i].ContextWindow = DefaultOllamaContextWindow
			}
		}
	}

	// llama.cpp server: /props has the context it was started with.
	if len(infos) == 1 && infos[0].ContextWindow == 0 {
		var props struct {
			Default struct {
				NCtx int64 `json:"n_ctx"`
			} `json:"default_generation_settings"`
		}
		if err := localGet(ctx, client, origin+"/props", s.APIKey, &props); err == nil && props.Default.NCtx > 0 {
			infos[0].ContextWindow = props.Default.NCtx
		}
	}
	return infos, nil
}

func ollamaLoadedContexts(ctx context.Context, client *http.Client, origin string) map[string]int64 {
	var ps struct {
		Models []struct {
			Name          string `json:"name"`
			Model         string `json:"model"`
			ContextLength int64  `json:"context_length"`
		} `json:"models"`
	}
	out := map[string]int64{}
	if err := localGet(ctx, client, origin+"/api/ps", "", &ps); err != nil {
		return out
	}
	for _, m := range ps.Models {
		out[m.Name] = m.ContextLength
		out[m.Model] = m.ContextLength
	}
	return out
}

// ProbeLocalContext asks an Ollama server which context size is actually in
// effect for the model. Ollama silently truncates prompts that exceed it, so
// knowing the real number matters. If the model is not loaded yet it is loaded
// first (empty-prompt request). Returns 0, nil when the server is not Ollama.
func ProbeLocalContext(ctx context.Context, s LocalSettings, apiModel string) (int64, error) {
	client := localHTTPClient(discoveryTimeout)
	origin := localOrigin(s.BaseURL)
	pctx, cancel := context.WithTimeout(ctx, discoveryTimeout)
	var ver struct {
		Version string `json:"version"`
	}
	err := localGet(pctx, client, origin+"/api/version", "", &ver)
	cancel()
	if err != nil || ver.Version == "" {
		return 0, nil
	}
	pctx, cancel = context.WithTimeout(ctx, discoveryTimeout)
	n := ollamaLoadedContexts(pctx, client, origin)[apiModel]
	cancel()
	if n > 0 {
		return n, nil
	}
	// Not loaded: load it (can take a while for big models).
	loadClient := localHTTPClient(5 * time.Minute)
	lctx, lcancel := context.WithTimeout(ctx, 5*time.Minute)
	defer lcancel()
	if err := localPost(lctx, loadClient, origin+"/api/generate", map[string]any{"model": apiModel, "keep_alive": "30m"}, nil); err != nil {
		return 0, err
	}
	pctx, cancel = context.WithTimeout(ctx, discoveryTimeout)
	defer cancel()
	return ollamaLoadedContexts(pctx, client, origin)[apiModel], nil
}

var (
	localMu        sync.RWMutex
	effectiveCtx   = map[ModelID]int64{}
	localToolsOK   = map[ModelID]bool{}
	localToolsKnow = map[ModelID]bool{}
)

// EffectiveContextWindow returns the context window that is really in effect
// for a model. For local models this may be lower than Model.ContextWindow
// after probing the server.
func EffectiveContextWindow(m Model) int64 {
	localMu.RLock()
	n, ok := effectiveCtx[m.ID]
	localMu.RUnlock()
	if ok && n > 0 {
		return n
	}
	return m.ContextWindow
}

// SetEffectiveContextWindow records the context size observed from a server.
func SetEffectiveContextWindow(id ModelID, n int64) {
	localMu.Lock()
	defer localMu.Unlock()
	if n > 0 {
		effectiveCtx[id] = n
	}
}

// SetLocalToolSupport records whether a local model can do tool calling.
func SetLocalToolSupport(id ModelID, ok bool) {
	localMu.Lock()
	defer localMu.Unlock()
	localToolsOK[id] = ok
	localToolsKnow[id] = true
}

// LocalToolSupport reports whether tools should be sent. known=false means
// "try it, and fall back if the server rejects it".
func LocalToolSupport(id ModelID) (ok bool, known bool) {
	localMu.RLock()
	defer localMu.RUnlock()
	return localToolsOK[id], localToolsKnow[id]
}

type localModelList struct {
	Data []localModel `json:"data"`
}

type localModel struct {
	ID                  string `json:"id"`
	Object              string `json:"object"`
	Type                string `json:"type"`
	Publisher           string `json:"publisher"`
	Arch                string `json:"arch"`
	CompatibilityType   string `json:"compatibility_type"`
	Quantization        string `json:"quantization"`
	State               string `json:"state"`
	MaxContextLength    int64  `json:"max_context_length"`
	LoadedContextLength int64  `json:"loaded_context_length"`
}

// NewLocalModel builds the Model for a local server model. Settings override
// anything the server reported.
func NewLocalModel(info LocalModelInfo, s LocalSettings) Model {
	window := s.ContextWindow
	if window <= 0 {
		window = info.ContextWindow
	}
	if window <= 0 {
		window = DefaultLocalContextWindow
	}
	maxTokens := s.MaxTokens
	if maxTokens <= 0 {
		// Reasoning models spend part of the budget on thinking.
		maxTokens = min(8192, window/4)
	}
	// max completion tokens must leave room for the prompt
	maxTokens = max(256, min(maxTokens, window/2))
	id := ModelID(LocalModelPrefix + info.ID)
	if info.Tools != nil && !s.DisableTools {
		SetLocalToolSupport(id, *info.Tools)
	}
	if s.DisableTools {
		SetLocalToolSupport(id, false)
	}
	return Model{
		ID:               id,
		Name:             friendlyModelName(info.ID),
		Provider:         ProviderLocal,
		APIModel:         cmpOr(info.APIName, info.ID),
		ContextWindow:    window,
		DefaultMaxTokens: maxTokens,
		// Local servers do not understand OpenAI's reasoning_effort parameter.
		CanReason:           false,
		SupportsAttachments: false,
	}
}

func cmpOr(a, b string) string {
	if a != "" {
		return a
	}
	return b
}

// EnsureOllamaContextModel makes Ollama run a model with the wanted context
// size. Ollama's OpenAI endpoint ignores per-request num_ctx and silently cuts
// the prompt to its default (often 4096 tokens), so we create a lightweight
// derived model ("<name>-oc<N>", metadata only, no weights are copied) that
// has PARAMETER num_ctx baked in. Returns the name to send to the server.
// If the server is not Ollama, or anything fails, the original name is
// returned together with an explanation.
func EnsureOllamaContextModel(ctx context.Context, s LocalSettings, name string, window, maxContext int64) (string, error) {
	if window <= 0 {
		return name, nil
	}
	if maxContext > 0 && window > maxContext {
		window = maxContext
	}
	client := localHTTPClient(discoveryTimeout)
	origin := localOrigin(s.BaseURL)
	var ver struct {
		Version string `json:"version"`
	}
	vctx, cancel := context.WithTimeout(ctx, discoveryTimeout)
	err := localGet(vctx, client, origin+"/api/version", "", &ver)
	cancel()
	if err != nil || ver.Version == "" {
		return name, nil // not Ollama
	}
	derived := fmt.Sprintf("%s-oc%d", name, window)
	var show struct {
		Parameters string `json:"parameters"`
	}
	sctx, cancel := context.WithTimeout(ctx, discoveryTimeout)
	err = localPost(sctx, client, origin+"/api/show", map[string]string{"model": derived}, &show)
	cancel()
	if err == nil {
		return derived, nil // already there
	}
	createClient := localHTTPClient(2 * time.Minute)
	cctx, cancel := context.WithTimeout(ctx, 2*time.Minute)
	defer cancel()
	body := map[string]any{"model": derived, "from": name, "parameters": map[string]any{"num_ctx": window}, "stream": false}
	if err := localPost(cctx, createClient, origin+"/api/create", body, nil); err != nil {
		body = map[string]any{"model": derived, "name": derived, "stream": false,
			"modelfile": fmt.Sprintf("FROM %s\nPARAMETER num_ctx %d\n", name, window)}
		if err2 := localPost(cctx, createClient, origin+"/api/create", body, nil); err2 != nil {
			return name, fmt.Errorf("could not create an Ollama model with num_ctx=%d (%v); start Ollama with OLLAMA_CONTEXT_LENGTH=%d instead", window, err2, window)
		}
	}
	return derived, nil
}

// RegisterLocalModel adds (or replaces) a model in SupportedModels.
// Call it during startup only; SupportedModels is not locked.
func RegisterLocalModel(m Model) {
	SupportedModels[m.ID] = m
	ProviderPopularity[ProviderLocal] = 0
}

// IsLocalModelID reports whether the ID names a local-server model.
func IsLocalModelID(id ModelID) bool {
	return strings.HasPrefix(string(id), LocalModelPrefix)
}

// LocalEnvEndpoint returns the endpoint given by environment variables, if any.
func LocalEnvEndpoint() string {
	if v := os.Getenv("LOCAL_ENDPOINT"); v != "" {
		return v
	}
	if v := os.Getenv("OLLAMA_HOST"); v != "" {
		return v
	}
	return ""
}

var modelInfoRegex = regexp.MustCompile(`(?i)^([a-z0-9]+)(?:[-_]?([rv]?\d[\.\d]*))?(?:[-_]?([a-z]+))?.*`)

func friendlyModelName(modelID string) string {
	mainID := modelID
	tag := ""

	if slash := strings.LastIndex(mainID, "/"); slash != -1 {
		mainID = mainID[slash+1:]
	}

	if at := strings.Index(modelID, "@"); at != -1 {
		mainID = modelID[:at]
		tag = modelID[at+1:]
	}

	match := modelInfoRegex.FindStringSubmatch(mainID)
	if match == nil {
		return modelID
	}

	capitalize := func(s string) string {
		if s == "" {
			return ""
		}
		runes := []rune(s)
		runes[0] = unicode.ToUpper(runes[0])
		return string(runes)
	}

	family := capitalize(match[1])
	version := ""
	label := ""

	if len(match) > 2 && match[2] != "" {
		version = strings.ToUpper(match[2])
	}

	if len(match) > 3 && match[3] != "" {
		label = capitalize(match[3])
	}

	var parts []string
	if family != "" {
		parts = append(parts, family)
	}
	if version != "" {
		parts = append(parts, version)
	}
	if label != "" {
		parts = append(parts, label)
	}
	if tag != "" {
		parts = append(parts, tag)
	}

	return strings.Join(parts, " ")
}
