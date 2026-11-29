package models

import (
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNormalizeLocalBaseURL(t *testing.T) {
	cases := map[string]string{
		"localhost:11434":                      "http://localhost:11434/v1",
		"http://localhost:11434":               "http://localhost:11434/v1",
		"http://localhost:11434/":              "http://localhost:11434/v1",
		"http://localhost:11434/v1":            "http://localhost:11434/v1",
		"http://host:8080/v1/":                 "http://host:8080/v1",
		"http://host:8080/v1/chat/completions": "http://host:8080/v1",
		"https://example.com/openai/v1/models": "https://example.com/openai/v1",
		"http://0.0.0.0:11434":                 "http://127.0.0.1:11434/v1",
		"  127.0.0.1:1234  ":                   "http://127.0.0.1:1234/v1",
	}
	for in, want := range cases {
		got, err := NormalizeLocalBaseURL(in)
		require.NoError(t, err, in)
		assert.Equal(t, want, got, in)
	}
	for _, bad := range []string{"", "ftp://x", "http://"} {
		_, err := NormalizeLocalBaseURL(bad)
		assert.Error(t, err, bad)
	}
}

func TestExplainLocalErrorConnectionRefused(t *testing.T) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	addr := l.Addr().String()
	l.Close() // nothing listens any more

	_, err = DiscoverLocalModels(context.Background(), LocalSettings{BaseURL: "http://" + addr + "/v1"})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "cannot connect to the local model server")
	assert.Contains(t, err.Error(), "ollama serve")
}

func TestLocalSettingsForModel(t *testing.T) {
	off := true
	s := LocalSettings{ContextWindow: 8192, Models: map[string]LocalModelOverride{
		"qwen3:27b": {ContextWindow: 32768, MaxTokens: 2048, DisableTools: &off},
	}}
	assert.Equal(t, int64(8192), s.ForModel("other").ContextWindow)
	ms := s.ForModel("Qwen3:27B") // case-insensitive
	assert.Equal(t, int64(32768), ms.ContextWindow)
	assert.Equal(t, int64(2048), ms.MaxTokens)
	assert.True(t, ms.DisableTools)
}

func TestNewLocalModelArbitraryNames(t *testing.T) {
	m := NewLocalModel(LocalModelInfo{ID: "huihui_ai/qwen3.5-abliterated:27B"}, LocalSettings{ContextWindow: 65536})
	assert.Equal(t, ModelID("local.huihui_ai/qwen3.5-abliterated:27B"), m.ID)
	assert.Equal(t, "huihui_ai/qwen3.5-abliterated:27B", m.APIModel)
	assert.Equal(t, int64(65536), m.ContextWindow)
	assert.False(t, m.CanReason, "reasoning_effort must not be sent to local servers")
	assert.LessOrEqual(t, m.DefaultMaxTokens, m.ContextWindow/2)

	unknown := NewLocalModel(LocalModelInfo{ID: "x"}, LocalSettings{})
	assert.Equal(t, DefaultLocalContextWindow, unknown.ContextWindow)

	derived := NewLocalModel(LocalModelInfo{ID: "qwen3:27b", APIName: "qwen3:27b-oc32768"}, LocalSettings{ContextWindow: 32768})
	assert.Equal(t, "qwen3:27b-oc32768", derived.APIModel)
	assert.Equal(t, ModelID("local.qwen3:27b"), derived.ID)
}

// fakeOllama implements just enough of Ollama's API.
func fakeOllama(t *testing.T, created *[]map[string]any) *httptest.Server {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]any{"data": []map[string]any{{"id": "qwen3:27b"}, {"id": "llama3:8b"}}})
	})
	mux.HandleFunc("/api/version", func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"version":"0.9.0"}`))
	})
	mux.HandleFunc("/api/ps", func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"models":[{"name":"qwen3:27b","model":"qwen3:27b","context_length":4096}]}`))
	})
	mux.HandleFunc("/api/show", func(w http.ResponseWriter, r *http.Request) {
		var req map[string]string
		json.NewDecoder(r.Body).Decode(&req)
		for _, c := range *created {
			if c["model"] == req["model"] {
				w.Write([]byte(`{"model_info":{}}`))
				return
			}
		}
		switch req["model"] {
		case "qwen3:27b":
			w.Write([]byte(`{"model_info":{"qwen3.context_length":40960},"capabilities":["completion","tools","thinking"]}`))
		case "llama3:8b":
			w.Write([]byte(`{"model_info":{"llama.context_length":8192},"capabilities":["completion"]}`))
		default:
			http.Error(w, "not found", 404)
		}
	})
	mux.HandleFunc("/api/create", func(w http.ResponseWriter, r *http.Request) {
		var req map[string]any
		json.NewDecoder(r.Body).Decode(&req)
		*created = append(*created, req)
		w.Write([]byte(`{"status":"success"}`))
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv
}

func TestDiscoverOllama(t *testing.T) {
	var created []map[string]any
	srv := fakeOllama(t, &created)
	infos, err := DiscoverLocalModels(context.Background(), LocalSettings{BaseURL: srv.URL + "/v1"})
	require.NoError(t, err)
	require.Len(t, infos, 2)
	byID := map[string]LocalModelInfo{}
	for _, i := range infos {
		byID[i.ID] = i
	}
	q := byID["qwen3:27b"]
	assert.Equal(t, int64(40960), q.MaxContext)
	assert.Equal(t, int64(4096), q.ContextWindow, "loaded context comes from /api/ps")
	require.NotNil(t, q.Tools)
	assert.True(t, *q.Tools)
	l := byID["llama3:8b"]
	require.NotNil(t, l.Tools)
	assert.False(t, *l.Tools, "capabilities without tools => tools off")
	assert.Equal(t, DefaultOllamaContextWindow, l.ContextWindow)
}

func TestEnsureOllamaContextModel(t *testing.T) {
	var created []map[string]any
	srv := fakeOllama(t, &created)
	s := LocalSettings{BaseURL: srv.URL + "/v1"}

	name, err := EnsureOllamaContextModel(context.Background(), s, "qwen3:27b", 32768, 40960)
	require.NoError(t, err)
	assert.Equal(t, "qwen3:27b-oc32768", name)
	require.Len(t, created, 1)
	assert.Equal(t, "qwen3:27b", created[0]["from"])
	params := created[0]["parameters"].(map[string]any)
	assert.EqualValues(t, 32768, params["num_ctx"])

	// second call finds the derived model and does not create it again
	name, err = EnsureOllamaContextModel(context.Background(), s, "qwen3:27b", 32768, 40960)
	require.NoError(t, err)
	assert.Equal(t, "qwen3:27b-oc32768", name)
	assert.Len(t, created, 1)

	// the request is clamped to what the model supports
	name, _ = EnsureOllamaContextModel(context.Background(), s, "qwen3:27b", 131072, 40960)
	assert.Equal(t, "qwen3:27b-oc40960", name)
}

func TestEnsureOllamaContextModelNotOllama(t *testing.T) {
	srv := httptest.NewServer(http.NotFoundHandler()) // e.g. llama.cpp / LM Studio
	defer srv.Close()
	name, err := EnsureOllamaContextModel(context.Background(), LocalSettings{BaseURL: srv.URL + "/v1"}, "m", 8192, 0)
	require.NoError(t, err)
	assert.Equal(t, "m", name)
}

func TestDiscoverOpenAICompatibleContext(t *testing.T) {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"data":[{"id":"Qwen/Qwen3-8B","max_model_len":32768}]}`))
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()
	infos, err := DiscoverLocalModels(context.Background(), LocalSettings{BaseURL: srv.URL + "/v1"})
	require.NoError(t, err)
	require.Len(t, infos, 1)
	assert.Equal(t, int64(32768), infos[0].ContextWindow, "vLLM max_model_len")
}

func TestEffectiveContextWindow(t *testing.T) {
	m := Model{ID: "local.ctx-test", ContextWindow: 16384}
	assert.Equal(t, int64(16384), EffectiveContextWindow(m))
	SetEffectiveContextWindow(m.ID, 4096)
	assert.Equal(t, int64(4096), EffectiveContextWindow(m))
}

func TestFriendlyModelNameKeepsArbitraryIDs(t *testing.T) {
	assert.False(t, strings.TrimSpace(friendlyModelName("qwen3:27b")) == "")
}
