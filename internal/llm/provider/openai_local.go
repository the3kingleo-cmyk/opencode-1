package provider

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
	"sync/atomic"
	"time"

	"github.com/opencode-ai/opencode/internal/llm/tools"
	"github.com/opencode-ai/opencode/internal/message"
)

// WithOpenAIDisableThinking asks local reasoning models to skip <think>.
func WithOpenAIDisableThinking() OpenAIOption {
	return func(options *openaiOptions) {
		options.disableThinking = true
	}
}

type atomicBool struct{ v atomic.Bool }

func (b *atomicBool) Load() bool   { return b.v.Load() }
func (b *atomicBool) Store(x bool) { b.v.Store(x) }

// WithOpenAILocal marks the client as talking to a local OpenAI-compatible
// server: no reasoning parameters, short tool descriptions, fail-fast dialing,
// tool-calling fallback and friendly connection errors.
func WithOpenAILocal() OpenAIOption {
	return func(options *openaiOptions) {
		options.local = true
	}
}

// thinkSplitter separates <think>...</think> reasoning from the answer in a
// token stream, even when a tag is split across chunks. Qwen3, DeepSeek-R1 and
// friends write their reasoning inline when the server does not split it out.
type thinkSplitter struct {
	inThink  bool
	buf      string
	trimLeft bool // swallow the blank lines that follow </think>
}

const (
	thinkOpen  = "<think>"
	thinkClose = "</think>"
)

// partialTagLen returns the length of the longest suffix of s that is a
// proper prefix of one of the tags.
func partialTagLen(s string, tags ...string) int {
	best := 0
	for _, tag := range tags {
		for n := min(len(tag)-1, len(s)); n > best; n-- {
			if strings.HasSuffix(s, tag[:n]) {
				best = n
				break
			}
		}
	}
	return best
}

func (t *thinkSplitter) feed(in string) (content, thinking string) {
	t.buf += in
	for {
		if t.inThink {
			if i := strings.Index(t.buf, thinkClose); i >= 0 {
				thinking += t.buf[:i]
				t.buf = t.buf[i+len(thinkClose):]
				t.inThink = false
				t.trimLeft = true
				continue
			}
			keep := partialTagLen(t.buf, thinkClose)
			thinking += t.buf[:len(t.buf)-keep]
			t.buf = t.buf[len(t.buf)-keep:]
			return
		}
		open := strings.Index(t.buf, thinkOpen)
		closeIdx := strings.Index(t.buf, thinkClose) // stray close tag: drop it
		switch {
		case open >= 0 && (closeIdx < 0 || open < closeIdx):
			content += t.take(t.buf[:open])
			t.buf = t.buf[open+len(thinkOpen):]
			t.inThink = true
			continue
		case closeIdx >= 0:
			content += t.take(t.buf[:closeIdx])
			t.buf = t.buf[closeIdx+len(thinkClose):]
			t.trimLeft = true
			continue
		}
		keep := partialTagLen(t.buf, thinkOpen, thinkClose)
		content += t.take(t.buf[:len(t.buf)-keep])
		t.buf = t.buf[len(t.buf)-keep:]
		return
	}
}

func (t *thinkSplitter) take(s string) string {
	if t.trimLeft {
		s = strings.TrimLeft(s, "\r\n\t ")
		if s != "" {
			t.trimLeft = false
		}
	}
	return s
}

// flush returns whatever is still buffered when the stream ends.
func (t *thinkSplitter) flush() (content, thinking string) {
	rest := t.buf
	t.buf = ""
	if t.inThink {
		return "", rest
	}
	return t.take(rest), ""
}

// stripThinking removes reasoning blocks from a complete answer.
func stripThinking(s string) string {
	var t thinkSplitter
	c, _ := t.feed(s)
	c2, _ := t.flush()
	return c + c2
}

var (
	toolCallBlockRe = regexp.MustCompile(`(?s)<tool_call>(.*?)(?:</tool_call>|$)`)
	xmlFunctionRe   = regexp.MustCompile(`(?s)<function=([^>\s]+)>(.*?)(?:</function>|$)`)
	xmlParameterRe  = regexp.MustCompile(`(?s)<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>`)
)

// toolCallsFromText rescues tool calls that local models write as plain text
// when the server did not turn them into structured tool_calls. Supported:
//
//	<tool_call>{"name": "view", "arguments": {...}}</tool_call>          (Qwen2.5 / Qwen3, Hermes)
//	<tool_call><function=view><parameter=file_path>x</parameter></function></tool_call>  (Qwen3-Coder, Qwen3.5)
//	{"name": "view", "arguments": {...}}                                  (bare JSON answer)
func (o *openaiClient) toolCallsFromText(content string, available []tools.BaseTool) []message.ToolCall {
	if !o.options.local || o.toolsDisabled.Load() || len(available) == 0 {
		return nil
	}
	return parseTextToolCalls(stripThinking(content), available)
}

func parseTextToolCalls(content string, available []tools.BaseTool) []message.ToolCall {
	var bodies []string
	for _, m := range toolCallBlockRe.FindAllStringSubmatch(content, -1) {
		if b := strings.TrimSpace(m[1]); b != "" {
			bodies = append(bodies, b)
		}
	}
	if len(bodies) == 0 {
		s := strings.TrimSpace(content)
		if strings.HasPrefix(s, "```") {
			s = strings.TrimPrefix(s, "```json")
			s = strings.TrimPrefix(s, "```")
			s = strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(s), "```"))
		}
		if strings.HasPrefix(s, "{") && strings.HasSuffix(s, "}") || strings.HasPrefix(s, "<function=") {
			bodies = append(bodies, s)
		}
	}
	var calls []message.ToolCall
	for i, body := range bodies {
		name, input, ok := parseOneTextToolCall(body, available)
		if !ok {
			continue
		}
		calls = append(calls, message.ToolCall{
			ID:       fmt.Sprintf("call_%d_%d", time.Now().UnixNano(), i),
			Name:     name,
			Input:    input,
			Type:     "function",
			Finished: true,
		})
	}
	return calls
}

func findTool(available []tools.BaseTool, name string) (tools.ToolInfo, bool) {
	for _, t := range available {
		if info := t.Info(); info.Name == name {
			return info, true
		}
	}
	return tools.ToolInfo{}, false
}

func parseOneTextToolCall(body string, available []tools.BaseTool) (name, input string, ok bool) {
	if m := xmlFunctionRe.FindStringSubmatch(body); m != nil && strings.HasPrefix(strings.TrimSpace(body), "<function=") {
		info, known := findTool(available, m[1])
		if !known {
			return "", "", false
		}
		args := map[string]any{}
		for _, p := range xmlParameterRe.FindAllStringSubmatch(m[2], -1) {
			args[p[1]] = typedParam(info, p[1], p[2])
		}
		data, _ := json.Marshal(args)
		return info.Name, string(data), true
	}
	var v struct {
		Name       string          `json:"name"`
		Arguments  json.RawMessage `json:"arguments"`
		Parameters json.RawMessage `json:"parameters"`
	}
	if err := json.Unmarshal([]byte(body), &v); err != nil || v.Name == "" {
		return "", "", false
	}
	if _, known := findTool(available, v.Name); !known {
		return "", "", false
	}
	args := v.Arguments
	if len(args) == 0 {
		args = v.Parameters
	}
	input = "{}"
	if len(args) > 0 && string(args) != "null" {
		var asString string
		if json.Unmarshal(args, &asString) == nil {
			input = asString // arguments given as an encoded JSON string
		} else {
			input = string(args)
		}
	}
	return v.Name, input, true
}

// typedParam converts the text of an XML-style parameter into the type the
// tool schema asks for.
func typedParam(info tools.ToolInfo, key, raw string) any {
	typ := ""
	if p, ok := info.Parameters[key].(map[string]any); ok {
		typ, _ = p["type"].(string)
	}
	if typ == "string" || typ == "" {
		return raw
	}
	var v any
	if err := json.Unmarshal([]byte(strings.TrimSpace(raw)), &v); err == nil {
		return v
	}
	return raw
}
