package config

import (
	"testing"

	"github.com/opencode-ai/opencode/internal/llm/models"
	"github.com/spf13/viper"
	"github.com/stretchr/testify/assert"
)

func clearLocalEnv(t *testing.T) {
	for _, k := range []string{"LOCAL_ENDPOINT", "OLLAMA_HOST", "LOCAL_MODEL", "LOCAL_API_KEY", "LOCAL_CONTEXT_WINDOW", "LOCAL_MAX_TOKENS", "LOCAL_TOOLS"} {
		t.Setenv(k, "")
	}
	viper.Reset()
	t.Cleanup(viper.Reset)
}

func TestResolveLocalSettingsFromEnv(t *testing.T) {
	clearLocalEnv(t)
	_, _, ok := resolveLocalSettings()
	assert.False(t, ok, "nothing configured: local provider stays off")

	t.Setenv("OLLAMA_HOST", "myvps")
	s, _, ok := resolveLocalSettings()
	assert.True(t, ok)
	assert.Equal(t, "http://myvps:11434/v1", s.BaseURL, "OLLAMA_HOST without a port gets Ollama's default port")

	t.Setenv("LOCAL_ENDPOINT", "localhost:8080")
	t.Setenv("LOCAL_MODEL", "local.qwen3:27b")
	t.Setenv("LOCAL_CONTEXT_WINDOW", "32768")
	t.Setenv("LOCAL_MAX_TOKENS", "2048")
	t.Setenv("LOCAL_TOOLS", "false")
	s, model, ok := resolveLocalSettings()
	assert.True(t, ok)
	assert.Equal(t, "http://localhost:8080/v1", s.BaseURL, "LOCAL_ENDPOINT wins over OLLAMA_HOST")
	assert.Equal(t, "qwen3:27b", model, "prefix is stripped")
	assert.Equal(t, int64(32768), s.ContextWindow)
	assert.Equal(t, int64(2048), s.MaxTokens)
	assert.True(t, s.DisableTools)
	assert.Equal(t, "dummy", s.APIKey)
}

func TestResolveLocalSettingsFromFile(t *testing.T) {
	clearLocalEnv(t)
	viper.Set("providers.local.baseURL", "http://127.0.0.1:11434")
	viper.Set("providers.local.contextWindow", 16384)
	viper.Set("providers.local.disableThinking", true)
	viper.Set("providers.local.models", []any{
		map[string]any{"id": "qwen3:27b", "contextWindow": float64(32768), "maxTokens": float64(4096)},
		map[string]any{"id": "local.hf.co/user/Qwen3-9B-uncensored:Q4_K_M", "contextWindow": float64(8192), "disableTools": true},
		map[string]any{"contextWindow": 1},
	})
	s, _, ok := resolveLocalSettings()
	assert.True(t, ok)
	assert.Equal(t, int64(16384), s.ContextWindow)
	assert.True(t, s.DisableThinking)
	assert.Len(t, s.Models, 2)
	assert.Equal(t, int64(32768), s.ForModel("qwen3:27b").ContextWindow)
	got := s.ForModel("hf.co/user/Qwen3-9B-uncensored:Q4_K_M") // dots, slashes and colons survive
	assert.Equal(t, int64(8192), got.ContextWindow)
	assert.True(t, got.DisableTools)
	assert.Equal(t, int64(16384), s.ForModel("other").ContextWindow)
}

func TestParseLocalModelOverridesIgnoresGarbage(t *testing.T) {
	assert.Nil(t, parseLocalModelOverrides(nil))
	assert.Nil(t, parseLocalModelOverrides("nope"))
	assert.Empty(t, parseLocalModelOverrides([]any{"x", 3, map[string]any{}}))
}

func TestNormalizeLocalModelID(t *testing.T) {
	old := localSettings
	defer func() { localSettings = old }()

	localSettings = nil
	_, changed := normalizeLocalModelID("qwen3:27b")
	assert.False(t, changed, "no local server configured: leave alone")

	localSettings = &models.LocalSettings{BaseURL: "http://x/v1"}
	id, changed := normalizeLocalModelID("qwen3:27b")
	assert.True(t, changed)
	assert.Equal(t, models.ModelID("local.qwen3:27b"), id)
	_, changed = normalizeLocalModelID("local.qwen3:27b")
	assert.False(t, changed)
	_, changed = normalizeLocalModelID(models.GPT4o)
	assert.False(t, changed, "built-in models are never rewritten")
}

func TestAutoApproveFlag(t *testing.T) {
	old := cfg
	defer func() { cfg = old }()
	cfg = nil
	SetAutoApprove(true) // no config loaded: must not panic
	assert.False(t, AutoApprove())
	cfg = &Config{}
	assert.False(t, AutoApprove())
	SetAutoApprove(true)
	assert.True(t, AutoApprove())
}
