package provider

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/opencode-ai/opencode/internal/llm/models"
	"github.com/opencode-ai/opencode/internal/llm/tools"
	"github.com/opencode-ai/opencode/internal/message"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type fakeTool struct{ name string }

func (f fakeTool) Info() tools.ToolInfo {
	return tools.ToolInfo{Name: f.name, Description: "does " + f.name, Parameters: map[string]any{
		"file_path": map[string]any{"type": "string"},
		"limit":     map[string]any{"type": "integer"},
	}, Required: []string{"file_path"}}
}
func (f fakeTool) Run(ctx context.Context, p tools.ToolCall) (tools.ToolResponse, error) {
	return tools.NewTextResponse("ok"), nil
}

func newLocalTestClient(t *testing.T, srv *httptest.Server, opts ...OpenAIOption) *openaiClient {
	t.Helper()
	all := append([]OpenAIOption{WithOpenAIBaseURL(srv.URL + "/v1"), WithOpenAILocal()}, opts...)
	c := newOpenAIClient(providerClientOptions{
		apiKey:        "dummy",
		model:         models.Model{ID: models.ModelID("local." + t.Name()), APIModel: "test", Provider: models.ProviderLocal},
		maxTokens:     256,
		systemMessage: "sys",
		openaiOptions: all,
	})
	return c.(*openaiClient)
}

func sse(w http.ResponseWriter, chunks ...string) {
	w.Header().Set("Content-Type", "text/event-stream")
	for _, c := range chunks {
		fmt.Fprintf(w, "data: %s\n\n", c)
	}
	fmt.Fprint(w, "data: [DONE]\n\n")
}

func collect(t *testing.T, ch <-chan ProviderEvent) (content, thinking string, final *ProviderResponse, err error) {
	t.Helper()
	timeout := time.After(20 * time.Second)
	for {
		select {
		case ev, ok := <-ch:
			if !ok {
				return
			}
			switch ev.Type {
			case EventContentDelta:
				content += ev.Content
			case EventThinkingDelta:
				thinking += ev.Content
			case EventComplete:
				final = ev.Response
			case EventError:
				err = ev.Error
			}
		case <-timeout:
			t.Fatal("stream did not finish")
		}
	}
}

func userMsg(text string) []message.Message {
	return []message.Message{{Role: message.User, Parts: []message.ContentPart{message.TextContent{Text: text}}}}
}

func TestStreamToolCallsWithoutIDsAndIndexes(t *testing.T) {
	// Some local servers send every tool call with index 0 and no id, or
	// the whole call in one chunk. Two calls must stay two calls.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sse(w,
			`{"choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"function":{"name":"view","arguments":"{\"file_path\":\"a.go\"}"}}]}}]}`,
			`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"view","arguments":"{\"file_path\":\"b.go\"}"}}]}}]}`,
			`{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
			`{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`)
	}))
	defer srv.Close()
	c := newLocalTestClient(t, srv)
	_, _, final, err := collect(t, c.stream(context.Background(), userMsg("hi"), []tools.BaseTool{fakeTool{"view"}}))
	require.NoError(t, err)
	require.NotNil(t, final)
	require.Len(t, final.ToolCalls, 2)
	assert.JSONEq(t, `{"file_path":"a.go"}`, final.ToolCalls[0].Input)
	assert.JSONEq(t, `{"file_path":"b.go"}`, final.ToolCalls[1].Input)
	assert.NotEmpty(t, final.ToolCalls[0].ID)
	assert.NotEqual(t, final.ToolCalls[0].ID, final.ToolCalls[1].ID)
	assert.Equal(t, message.FinishReasonToolUse, final.FinishReason)
	assert.EqualValues(t, 10, final.Usage.InputTokens)
}

func TestStreamIncrementalToolCall(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sse(w,
			`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"view","arguments":""}}]}}]}`,
			`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"file_"}}]}}]}`,
			`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"path\":\"x\"}"}}]}}]}`,
			`{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`)
	}))
	defer srv.Close()
	c := newLocalTestClient(t, srv)
	_, _, final, err := collect(t, c.stream(context.Background(), userMsg("hi"), []tools.BaseTool{fakeTool{"view"}}))
	require.NoError(t, err)
	require.Len(t, final.ToolCalls, 1)
	assert.Equal(t, "call_1", final.ToolCalls[0].ID)
	assert.JSONEq(t, `{"file_path":"x"}`, final.ToolCalls[0].Input)
}

func TestStreamEmptyChoicesDoesNotPanic(t *testing.T) {
	// A stream with no choices used to crash with index out of range.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sse(w, `{"choices":[]}`)
	}))
	defer srv.Close()
	c := newLocalTestClient(t, srv)
	_, _, final, err := collect(t, c.stream(context.Background(), userMsg("hi"), nil))
	assert.Nil(t, final)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "without sending anything")
}

func TestStreamThinkingIsSeparated(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sse(w,
			`{"choices":[{"index":0,"delta":{"content":"<thi"}}]}`,
			`{"choices":[{"index":0,"delta":{"content":"nk>plan the "}}]}`,
			`{"choices":[{"index":0,"delta":{"content":"answer</th"}}]}`,
			`{"choices":[{"index":0,"delta":{"content":"ink>\n\nThe answer is 42."}}]}`,
			`{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`)
	}))
	defer srv.Close()
	c := newLocalTestClient(t, srv)
	content, thinking, final, err := collect(t, c.stream(context.Background(), userMsg("hi"), nil))
	require.NoError(t, err)
	assert.Equal(t, "The answer is 42.", content)
	assert.Equal(t, "plan the answer", thinking)
	assert.Equal(t, "The answer is 42.", final.Content)
}

func TestStreamReasoningContentField(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sse(w,
			`{"choices":[{"index":0,"delta":{"reasoning_content":"hmm "}}]}`,
			`{"choices":[{"index":0,"delta":{"reasoning":"ok"}}]}`,
			`{"choices":[{"index":0,"delta":{"content":"done"},"finish_reason":"stop"}]}`)
	}))
	defer srv.Close()
	c := newLocalTestClient(t, srv)
	content, thinking, _, err := collect(t, c.stream(context.Background(), userMsg("hi"), nil))
	require.NoError(t, err)
	assert.Equal(t, "done", content)
	assert.Equal(t, "hmm ok", thinking)
}

func TestToolsFallbackWhenModelHasNoToolSupport(t *testing.T) {
	var withTools, withoutTools atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		json.NewDecoder(r.Body).Decode(&body)
		if _, ok := body["tools"]; ok {
			withTools.Add(1)
			w.WriteHeader(400)
			w.Write([]byte(`{"error":{"message":"registry.ollama.ai/library/gemma:2b does not support tools","type":"api_error"}}`))
			return
		}
		withoutTools.Add(1)
		sse(w, `{"choices":[{"index":0,"delta":{"content":"plain answer"},"finish_reason":"stop"}]}`)
	}))
	defer srv.Close()
	c := newLocalTestClient(t, srv)
	content, _, final, err := collect(t, c.stream(context.Background(), userMsg("hi"), []tools.BaseTool{fakeTool{"view"}}))
	require.NoError(t, err)
	assert.Equal(t, "plain answer", content)
	require.NotNil(t, final)
	assert.EqualValues(t, 1, withTools.Load())
	assert.EqualValues(t, 1, withoutTools.Load())
	ok, known := models.LocalToolSupport(models.ModelID("local." + t.Name()))
	assert.True(t, known)
	assert.False(t, ok)

	// later requests do not even try tools again
	_, _, _, err = collect(t, c.stream(context.Background(), userMsg("again"), []tools.BaseTool{fakeTool{"view"}}))
	require.NoError(t, err)
	assert.EqualValues(t, 1, withTools.Load())
}

func TestContextLengthErrorIsRecognised(t *testing.T) {
	for _, msg := range []string{
		`{"error":{"message":"request (9000 tokens) exceeds the available context size (4096 tokens), try increasing it","type":"exceed_context_size_error"}}`,
		`{"error":{"message":"This model's maximum context length is 8192 tokens. However, you requested 9000","code":"context_length_exceeded"}}`,
		`{"error":{"message":"the prompt is too long"}}`,
	} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(400)
			w.Write([]byte(msg))
		}))
		c := newLocalTestClient(t, srv)
		_, _, _, err := collect(t, c.stream(context.Background(), userMsg("hi"), nil))
		srv.Close()
		require.Error(t, err)
		assert.True(t, errors.Is(err, ErrContextLength), msg)
		assert.True(t, IsContextLengthError(err))
	}
	assert.False(t, IsContextLengthError(errors.New("rate limit: too many tokens per minute")))
}

func TestServerDownGivesActionableError(t *testing.T) {
	l, _ := net.Listen("tcp", "127.0.0.1:0")
	addr := l.Addr().String()
	l.Close()
	c := newOpenAIClient(providerClientOptions{
		apiKey:        "dummy",
		model:         models.Model{ID: "local.test", APIModel: "test", Provider: models.ProviderLocal},
		openaiOptions: []OpenAIOption{WithOpenAIBaseURL("http://" + addr + "/v1"), WithOpenAILocal()},
	}).(*openaiClient)
	start := time.Now()
	_, _, _, err := collect(t, c.stream(context.Background(), userMsg("hi"), nil))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "cannot connect to the local model server")
	assert.Less(t, time.Since(start), 5*time.Second, "must fail fast, not retry for minutes")
}

func TestServerErrorRetriesAreBoundedForLocal(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(500)
		w.Write([]byte(`{"error":{"message":"model failed to load"}}`))
	}))
	defer srv.Close()
	c := newLocalTestClient(t, srv)
	_, _, _, err := collect(t, c.stream(context.Background(), userMsg("hi"), nil))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "model failed to load")
	assert.LessOrEqual(t, int(calls.Load()), 3)
}

func TestCancelStopsStream(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n")
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}))
	defer srv.Close()
	ctx, cancel := context.WithCancel(context.Background())
	c := newLocalTestClient(t, srv)
	ch := c.stream(ctx, userMsg("hi"), nil)
	<-ch // first delta
	cancel()
	_, _, _, err := collect(t, ch)
	if err != nil {
		assert.True(t, errors.Is(err, context.Canceled), err.Error())
	}
}

func TestNonStreamingSendEmptyChoices(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"choices":[]}`))
	}))
	defer srv.Close()
	c := newLocalTestClient(t, srv)
	_, err := c.send(context.Background(), userMsg("hi"), nil)
	require.Error(t, err)
}

func TestLocalRequestShape(t *testing.T) {
	var got map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		json.NewDecoder(r.Body).Decode(&got)
		sse(w, `{"choices":[{"index":0,"delta":{"content":"x"},"finish_reason":"stop"}]}`)
	}))
	defer srv.Close()
	c := newLocalTestClient(t, srv, WithOpenAIDisableThinking())
	_, _, _, err := collect(t, c.stream(context.Background(), userMsg("hi"), nil))
	require.NoError(t, err)
	assert.Nil(t, got["max_completion_tokens"])
	assert.EqualValues(t, 256, got["max_tokens"])
	assert.Equal(t, "none", got["reasoning_effort"])
	kwargs, _ := got["chat_template_kwargs"].(map[string]any)
	assert.Equal(t, false, kwargs["enable_thinking"])
}

func TestSanitizeToolPairs(t *testing.T) {
	call := message.ToolCall{ID: "c1", Name: "view", Input: "{}"}
	msgs := []message.Message{
		{Role: message.User, Parts: []message.ContentPart{message.TextContent{Text: "go"}}},
		{Role: message.Assistant, Parts: []message.ContentPart{call}},                               // result missing (interrupted)
		{Role: message.Assistant, Parts: []message.ContentPart{message.Finish{}}},                   // empty
		{Role: message.Tool, Parts: []message.ContentPart{message.ToolResult{ToolCallID: "ghost"}}}, // orphan
		{Role: message.User, Parts: []message.ContentPart{message.TextContent{Text: "again"}}},
	}
	out := sanitizeToolPairs(msgs)
	require.Len(t, out, 4)
	assert.Equal(t, message.Assistant, out[1].Role)
	assert.Equal(t, message.Tool, out[2].Role)
	require.Len(t, out[2].ToolResults(), 1)
	assert.Equal(t, "c1", out[2].ToolResults()[0].ToolCallID)
	assert.Equal(t, message.User, out[3].Role)
}

func TestThinkSplitterEveryChunking(t *testing.T) {
	text := "<think>abc</think>\n\nfinal answer"
	for size := 1; size <= len(text); size++ {
		var sp thinkSplitter
		var c, th string
		for i := 0; i < len(text); i += size {
			end := min(i+size, len(text))
			a, b := sp.feed(text[i:end])
			c += a
			th += b
		}
		a, b := sp.flush()
		c += a
		th += b
		assert.Equal(t, "final answer", c, "chunk size %d", size)
		assert.Equal(t, "abc", th, "chunk size %d", size)
	}
	assert.Equal(t, "no tags < here", stripThinking("no tags < here"))
	assert.Equal(t, "after", stripThinking("</think>after"), "stray close tag is dropped")
}

func TestParseTextToolCallsQwenFormats(t *testing.T) {
	avail := []tools.BaseTool{fakeTool{"view"}, fakeTool{"bash"}}

	hermes := "I'll look.\n<tool_call>\n{\"name\": \"view\", \"arguments\": {\"file_path\": \"main.go\", \"limit\": 10}}\n</tool_call>"
	calls := parseTextToolCalls(hermes, avail)
	require.Len(t, calls, 1)
	assert.Equal(t, "view", calls[0].Name)
	assert.JSONEq(t, `{"file_path":"main.go","limit":10}`, calls[0].Input)

	xml := "<tool_call>\n<function=view>\n<parameter=file_path>\ncmd/root.go\n</parameter>\n<parameter=limit>\n20\n</parameter>\n</function>\n</tool_call>"
	calls = parseTextToolCalls(xml, avail)
	require.Len(t, calls, 1)
	assert.JSONEq(t, `{"file_path":"cmd/root.go","limit":20}`, calls[0].Input, "integer parameter typed from the schema")

	two := "<tool_call>{\"name\":\"view\",\"arguments\":{\"file_path\":\"a\"}}</tool_call><tool_call>{\"name\":\"bash\",\"arguments\":{\"file_path\":\"b\"}}</tool_call>"
	calls = parseTextToolCalls(two, avail)
	require.Len(t, calls, 2)
	assert.NotEqual(t, calls[0].ID, calls[1].ID)

	bare := "```json\n{\"name\": \"bash\", \"parameters\": {\"file_path\": \"x\"}}\n```"
	require.Len(t, parseTextToolCalls(bare, avail), 1)

	assert.Empty(t, parseTextToolCalls("<tool_call>{\"name\":\"rm_rf\",\"arguments\":{}}</tool_call>", avail), "unknown tools are ignored")
	assert.Empty(t, parseTextToolCalls("just talking about {braces}", avail))
}

func TestTextToolCallRescueInStream(t *testing.T) {
	// llama.cpp / LM Studio without a tool parser: the call arrives as text.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sse(w,
			`{"choices":[{"index":0,"delta":{"content":"<think>need file</think><tool_call>{\"name\":\"view\","}}]}`,
			`{"choices":[{"index":0,"delta":{"content":"\"arguments\":{\"file_path\":\"x.go\"}}</tool_call>"},"finish_reason":"stop"}]}`)
	}))
	defer srv.Close()
	c := newLocalTestClient(t, srv)
	_, _, final, err := collect(t, c.stream(context.Background(), userMsg("hi"), []tools.BaseTool{fakeTool{"view"}}))
	require.NoError(t, err)
	require.Len(t, final.ToolCalls, 1)
	assert.Equal(t, message.FinishReasonToolUse, final.FinishReason)
	assert.JSONEq(t, `{"file_path":"x.go"}`, final.ToolCalls[0].Input)
}

func TestShortenDescription(t *testing.T) {
	long := strings.Repeat("Sentence number one. ", 100)
	short := shortenDescription(long, 600)
	assert.LessOrEqual(t, len(short), 603)
	assert.True(t, strings.HasSuffix(short, "."))
	assert.Equal(t, "tiny", shortenDescription("tiny", 600))
}

func TestEmptyLocalReplyIsAnError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sse(w,
			`{"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":"stop"}]}`,
			`{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30}}`)
	}))
	defer srv.Close()
	c := newLocalTestClient(t, srv)
	_, _, final, err := collect(t, c.stream(context.Background(), userMsg("hi"), []tools.BaseTool{fakeTool{"view"}}))
	assert.Nil(t, final)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "empty reply")
	assert.Contains(t, err.Error(), "LOCAL_TOOLS=false")
}

func TestOnlyThinkingHitMaxTokens(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sse(w, `{"choices":[{"index":0,"delta":{"reasoning_content":"thinking forever"},"finish_reason":"length"}]}`)
	}))
	defer srv.Close()
	c := newLocalTestClient(t, srv)
	_, _, _, err := collect(t, c.stream(context.Background(), userMsg("hi"), nil))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "disableThinking")
}
