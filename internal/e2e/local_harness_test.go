// Package e2e exercises the whole harness (config -> local provider ->
// agent -> SQLite sessions) against a fake OpenAI-compatible server.
package e2e

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/opencode-ai/opencode/internal/config"
	"github.com/opencode-ai/opencode/internal/db"
	"github.com/opencode-ai/opencode/internal/llm/agent"
	"github.com/opencode-ai/opencode/internal/llm/tools"
	"github.com/opencode-ai/opencode/internal/message"
	"github.com/opencode-ai/opencode/internal/session"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type reqInfo struct {
	System   string
	Texts    []string // all message texts in order
	HasTools bool
	Summary  bool // this was a summarization request
}

type fakeServer struct {
	*httptest.Server
	mu   sync.Mutex
	reqs []reqInfo
}

func (f *fakeServer) requests() []reqInfo {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]reqInfo(nil), f.reqs...)
}

func newFakeServer(t *testing.T, filePath string) *fakeServer {
	f := &fakeServer{}
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"data":[{"id":"fake:1b"}]}`))
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Stream   bool             `json:"stream"`
			Tools    []any            `json:"tools"`
			Messages []map[string]any `json:"messages"`
		}
		json.NewDecoder(r.Body).Decode(&body)
		info := reqInfo{HasTools: len(body.Tools) > 0}
		lastRole := ""
		for _, m := range body.Messages {
			role, _ := m["role"].(string)
			text := contentText(m["content"])
			if role == "system" {
				info.System = text
			}
			info.Texts = append(info.Texts, role+": "+text)
			lastRole = role
		}
		last := ""
		if n := len(info.Texts); n > 0 {
			last = info.Texts[n-1]
		}
		info.Summary = strings.Contains(last, "Here is a conversation between")
		f.mu.Lock()
		f.reqs = append(f.reqs, info)
		f.mu.Unlock()

		content, toolCall := "", ""
		switch {
		case info.Summary:
			content = "SUMMARY-MARKER: the user is working on notes.txt"
		case lastRole == "tool":
			content = "Finished: the file says hello."
		case info.HasTools && strings.Contains(last, "read the file"):
			toolCall = fmt.Sprintf(`{"file_path":%q}`, filePath)
		default:
			content = "Noted."
		}
		if !body.Stream {
			w.Header().Set("Content-Type", "application/json")
			msg := map[string]any{"role": "assistant", "content": content}
			if toolCall != "" {
				msg["content"] = ""
				msg["tool_calls"] = []any{map[string]any{"id": "call_1", "type": "function", "function": map[string]any{"name": "view", "arguments": toolCall}}}
			}
			json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"index": 0, "message": msg, "finish_reason": "stop"}},
				"usage": map[string]any{"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}})
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		if toolCall != "" {
			b, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"index": 0, "delta": map[string]any{"tool_calls": []any{map[string]any{"index": 0, "id": "call_1", "type": "function", "function": map[string]any{"name": "view", "arguments": toolCall}}}}}}})
			fmt.Fprintf(w, "data: %s\n\n", b)
			fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n")
		} else {
			b, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"index": 0, "delta": map[string]any{"content": content}, "finish_reason": "stop"}}})
			fmt.Fprintf(w, "data: %s\n\n", b)
		}
		fmt.Fprint(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":10,\"total_tokens\":110}}\n\ndata: [DONE]\n\n")
	})
	f.Server = httptest.NewServer(mux)
	t.Cleanup(f.Close)
	return f
}

func TestLocalHarness(t *testing.T) {
	work := t.TempDir()
	notes := filepath.Join(work, "notes.txt")
	require.NoError(t, os.WriteFile(notes, []byte("hello from notes\n"), 0o644))
	require.NoError(t, os.WriteFile(filepath.Join(work, "OpenCode.md"), []byte("PROJECT-MEMORY: run tests with go test ./...\n"), 0o644))
	srv := newFakeServer(t, notes)

	for _, k := range []string{"OLLAMA_HOST", "LOCAL_MODEL", "LOCAL_TOOLS", "LOCAL_MAX_TOKENS"} {
		t.Setenv(k, "")
	}
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(home, ".config"))
	t.Setenv("LOCAL_ENDPOINT", srv.URL)
	t.Setenv("LOCAL_CONTEXT_WINDOW", "8192")
	for _, k := range []string{"ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "XAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "GITHUB_TOKEN"} {
		t.Setenv(k, "")
	}

	_, err := config.Load(work, false)
	require.NoError(t, err)
	cfg := config.Get()
	// No cloud keys anywhere: all four agents must use the local model.
	for _, a := range []config.AgentName{config.AgentCoder, config.AgentSummarizer, config.AgentTitle, config.AgentTask} {
		assert.Equal(t, "local.fake:1b", string(cfg.Agents[a].Model), "agent %s", a)
	}

	conn, err := db.Connect()
	require.NoError(t, err)
	defer conn.Close()

	start := func() (agent.Service, session.Service, message.Service) {
		q := db.New(conn)
		sessions, messages := session.NewService(q), message.NewService(q)
		a, err := agent.NewAgent(config.AgentCoder, sessions, messages, []tools.BaseTool{tools.NewViewTool(nil)})
		require.NoError(t, err)
		return a, sessions, messages
	}
	run := func(a agent.Service, sid, text string) message.Message {
		ch, err := a.Run(context.Background(), sid, text)
		require.NoError(t, err)
		select {
		case ev := <-ch:
			require.NoError(t, ev.Error)
			return ev.Message
		case <-time.After(60 * time.Second):
			t.Fatal("agent did not finish")
		}
		return message.Message{}
	}

	a, sessions, messages := start()
	sess, err := sessions.Create(context.Background(), "t")
	require.NoError(t, err)

	// 1. A full tool round trip works and uses the project memory file.
	reply := run(a, sess.ID, "please read the file")
	assert.Contains(t, reply.Content().String(), "Finished")
	reqs := srv.requests()
	require.NotEmpty(t, reqs)
	for _, r := range reqs {
		if !r.Summary {
			assert.Contains(t, r.System, "PROJECT-MEMORY", "OpenCode.md is part of every request")
		}
	}
	last := reqs[len(reqs)-1]
	assert.Contains(t, strings.Join(last.Texts, "\n"), "hello from notes", "tool result was sent back to the model")

	// 2. Auto-compaction while the conversation grows: the old turns are
	// summarized by the local model and the summary is carried forward.
	big := strings.Repeat("filler words to take up room. ", 200) // ~6000 chars
	for i := 0; i < 8; i++ {
		run(a, sess.ID, fmt.Sprintf("note %d: %s", i, big))
	}
	var summaryAsked bool
	for _, r := range srv.requests() {
		summaryAsked = summaryAsked || r.Summary
	}
	assert.True(t, summaryAsked, "the summarizer ran on the local model")
	lastReq := srv.requests()[len(srv.requests())-1]
	assert.Contains(t, strings.Join(lastReq.Texts, "\n"), "SUMMARY-MARKER", "summary is part of the next request")
	assert.Contains(t, lastReq.System, "PROJECT-MEMORY")
	// the window is respected: ~3 bytes per token
	total := 0
	for _, s := range lastReq.Texts {
		total += len(s)
	}
	assert.Less(t, total/3, 8192, "request fits the context window")

	// 3. Restart: a fresh agent on the same SQLite database resumes the session.
	a2, sessions2, messages2 := start()
	stored, err := messages2.List(context.Background(), sess.ID)
	require.NoError(t, err)
	assert.GreaterOrEqual(t, len(stored), 18)
	reply = run(a2, sess.ID, "short follow-up")
	assert.Contains(t, reply.Content().String(), "Noted")
	lastReq = srv.requests()[len(srv.requests())-1]
	joined := strings.Join(lastReq.Texts, "\n")
	assert.Contains(t, joined, "short follow-up")
	assert.Contains(t, joined, "note 7", "the most recent history is still there after a restart")
	total = 0
	for _, s := range lastReq.Texts {
		total += len(s)
	}
	assert.Less(t, total/3, 8192)

	// 4. Manual /compact: the summary becomes the start of the continued session.
	events := a2.Subscribe(context.Background())
	require.NoError(t, a2.Summarize(context.Background(), sess.ID))
	deadline := time.After(60 * time.Second)
	done := false
	for !done {
		select {
		case ev := <-events:
			if ev.Payload.Error != nil {
				t.Fatalf("summarize failed: %v", ev.Payload.Error)
			}
			done = ev.Payload.Done
		case <-deadline:
			t.Fatal("summarize did not finish")
		}
	}
	s2, err := sessions2.Get(context.Background(), sess.ID)
	require.NoError(t, err)
	assert.NotEmpty(t, s2.SummaryMessageID)
	run(a2, sess.ID, "continue after compact")
	lastReq = srv.requests()[len(srv.requests())-1]
	joined = strings.Join(lastReq.Texts, "\n")
	assert.Contains(t, joined, "SUMMARY-MARKER")
	assert.NotContains(t, joined, "note 0:", "history before the summary is not resent")
	assert.Contains(t, joined, "continue after compact")
	_ = messages
}

// contentText flattens an OpenAI message content, which is either a string
// or a list of {"type":"text","text":...} parts.
func contentText(v any) string {
	switch c := v.(type) {
	case string:
		return c
	case []any:
		var sb strings.Builder
		for _, p := range c {
			if m, ok := p.(map[string]any); ok {
				if t, ok := m["text"].(string); ok {
					sb.WriteString(t)
				}
			}
		}
		return sb.String()
	}
	return ""
}
