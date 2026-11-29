package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/opencode-ai/opencode/internal/config"
	"github.com/opencode-ai/opencode/internal/llm/models"
	"github.com/opencode-ai/opencode/internal/llm/provider"
	"github.com/opencode-ai/opencode/internal/llm/tokens"
	"github.com/opencode-ai/opencode/internal/llm/tools"
	"github.com/opencode-ai/opencode/internal/logging"
	"github.com/opencode-ai/opencode/internal/message"
)

// This file keeps conversations inside the model's context window:
//   - every tool result is capped before it is stored;
//   - before each request the history is estimated and, if it will not fit,
//     old tool output is shrunk, then old messages are summarized;
//   - if the server still reports a context-length error the request is
//     retried with a smaller budget (a bounded number of times).

const (
	absoluteMaxToolResultChars = 60000
	minToolResultChars         = 4000
	oldToolResultChars         = 1200
	keepRecentMessages         = 6
)

// maxToolResultChars is how much of one tool result may be shown to the model.
func maxToolResultChars(window int64) int {
	if window <= 0 {
		return 30000
	}
	c := int(window / 6 * 3) // a sixth of the window, ~3 bytes per token
	return max(minToolResultChars, min(c, absoluteMaxToolResultChars))
}

// truncateMiddle keeps the start and the end of s, which is where the useful
// parts of command output and files usually are.
func truncateMiddle(s string, limit int) string {
	if limit <= 0 || len(s) <= limit {
		return s
	}
	marker := fmt.Sprintf("\n\n[... %d characters truncated to fit the context window; use a narrower request (grep, line ranges) to see the rest ...]\n\n", len(s)-limit)
	room := limit - len(marker)
	if room < 200 {
		room = limit
		marker = "\n[...truncated...]\n"
	}
	head := room * 7 / 10
	tail := room - head
	h := s[:head]
	for len(h) > 0 && !utf8.ValidString(h) {
		h = h[:len(h)-1]
	}
	t := s[len(s)-tail:]
	for len(t) > 0 && !utf8.ValidString(t) {
		t = t[1:]
	}
	return h + marker + t
}

func estimateMessage(m message.Message) int64 {
	n := int64(tokens.PerMessageOverhead)
	for _, p := range m.Parts {
		switch v := p.(type) {
		case message.TextContent:
			n += tokens.Estimate(v.Text)
		case message.ToolCall:
			n += tokens.Estimate(v.Name) + tokens.Estimate(v.Input)
		case message.ToolResult:
			n += tokens.Estimate(v.Content)
		case message.BinaryContent:
			n += tokens.ImageTokens
		}
	}
	return n
}

func estimateMessages(msgs []message.Message) int64 {
	var n int64
	for _, m := range msgs {
		n += estimateMessage(m)
	}
	return n
}

func estimateTools(ts []tools.BaseTool, local bool) int64 {
	var n int64
	for _, t := range ts {
		info := t.Info()
		desc := len(info.Description)
		if local {
			desc = min(desc, 600)
		}
		params, _ := json.Marshal(info.Parameters)
		n += int64(desc+len(info.Name)+len(params)+2) / 3
	}
	return n
}

// mapParts returns a copy of msg whose parts were transformed by fn.
func mapParts(msg message.Message, fn func(message.ContentPart) message.ContentPart) message.Message {
	parts := make([]message.ContentPart, len(msg.Parts))
	for i, p := range msg.Parts {
		parts[i] = fn(p)
	}
	msg.Parts = parts
	return msg
}

// capToolResults shortens every tool result longer than limit characters.
func capToolResults(msgs []message.Message, limit int) []message.Message {
	out := make([]message.Message, len(msgs))
	for i, m := range msgs {
		if m.Role != message.Tool {
			out[i] = m
			continue
		}
		out[i] = mapParts(m, func(p message.ContentPart) message.ContentPart {
			if tr, ok := p.(message.ToolResult); ok && len(tr.Content) > limit {
				tr.Content = truncateMiddle(tr.Content, limit)
				return tr
			}
			return p
		})
	}
	return out
}

func textMessage(role message.MessageRole, text string) message.Message {
	return message.Message{Role: role, Parts: []message.ContentPart{message.TextContent{Text: text}}}
}

const summaryHeader = "Summary of the earlier part of this conversation (older messages were removed to fit the context window):\n\n"

// withSummary replaces msgs[:cut] with the summary text, taking care not to
// produce two user messages in a row (some chat templates reject that).
func withSummary(summary string, rest []message.Message) []message.Message {
	text := summaryHeader + summary
	if len(rest) > 0 && rest[0].Role == message.User {
		first := mapParts(rest[0], func(p message.ContentPart) message.ContentPart {
			return p
		})
		merged := false
		for i, p := range first.Parts {
			if tc, ok := p.(message.TextContent); ok && !merged {
				first.Parts[i] = message.TextContent{Text: text + "\n\n---\n\nCurrent request:\n" + tc.Text}
				merged = true
			}
		}
		if merged {
			return append([]message.Message{first}, rest[1:]...)
		}
	}
	return append([]message.Message{textMessage(message.User, text)}, rest...)
}

type cachedSummary struct {
	lastID  string // last message that the summary covers
	summary string
}

type contextManager struct {
	summaries sync.Map // sessionID -> cachedSummary
	probed    sync.Map // model id -> bool
}

// inputBudget is the number of tokens the conversation itself may use.
func (a *agent) inputBudget() int64 {
	model := a.provider.Model()
	window := models.EffectiveContextWindow(model)
	if window <= 0 {
		return 1 << 40 // unknown window: do not interfere
	}
	reply := model.DefaultMaxTokens
	if cfg := config.Get(); cfg != nil {
		if ac, ok := cfg.Agents[a.name]; ok && ac.MaxTokens > 0 {
			reply = ac.MaxTokens
		}
	}
	reply = min(reply, window/3)
	overhead := a.systemTokens + estimateTools(a.tools, model.Provider == models.ProviderLocal)
	margin := window/20 + 200
	budget := window - reply - overhead - margin
	if budget < window/8 {
		// The prompt and tool definitions alone nearly fill the window.
		if !a.warnedTiny {
			a.warnedTiny = true
			logging.WarnPersist(fmt.Sprintf("The context window (%d tokens) is very small for a coding agent: instructions and tools use about %d. Raise contextWindow for this model (see README).", window, overhead))
		}
		budget = window / 8
	}
	return budget
}

// fitHistory returns the messages to send. shrink (0<shrink<=1) scales the
// budget down after a context-length error.
func (a *agent) fitHistory(ctx context.Context, sessionID string, msgs []message.Message, shrink float64) []message.Message {
	budget := int64(float64(a.inputBudget()) * shrink)
	window := models.EffectiveContextWindow(a.provider.Model())
	msgs = a.applyCachedSummary(sessionID, msgs)
	msgs = capToolResults(msgs, maxToolResultChars(window))
	if estimateMessages(msgs) <= budget {
		return msgs
	}

	// 1. shrink older tool output.
	if len(msgs) > keepRecentMessages {
		old := capToolResults(msgs[:len(msgs)-keepRecentMessages], oldToolResultChars)
		msgs = append(append([]message.Message{}, old...), msgs[len(msgs)-keepRecentMessages:]...)
		if estimateMessages(msgs) <= budget {
			return msgs
		}
	}

	// 2. summarize the oldest part, keep a recent tail verbatim.
	autoCompact := true
	if cfg := config.Get(); cfg != nil {
		autoCompact = cfg.AutoCompact
	}
	cut := tailStart(msgs, budget/2)
	if cut > 0 {
		head, rest := msgs[:cut], msgs[cut:]
		var summary string
		if autoCompact {
			logging.InfoPersist("Conversation is close to the context limit; summarizing older messages...")
			s, err := a.summarizeMessages(ctx, head, budget)
			if err != nil {
				logging.WarnPersist(fmt.Sprintf("Could not summarize (%v); dropping older messages instead.", err))
			}
			summary = s
		}
		if summary == "" {
			summary = "(Older messages were dropped to fit the context window.)\n" + transcriptTail(head, int(budget/6)*3)
		}
		if head[len(head)-1].ID != "" {
			a.ctxMgr.summaries.Store(sessionID, cachedSummary{lastID: head[len(head)-1].ID, summary: summary})
		}
		msgs = withSummary(summary, rest)
		if estimateMessages(msgs) <= budget {
			return msgs
		}
	}

	// 3. last resort: squeeze the largest messages, then drop the oldest.
	for i := 0; i < 64 && estimateMessages(msgs) > budget; i++ {
		idx, size := -1, 0
		for j, m := range msgs {
			if n := messageTextLen(m); n > size {
				idx, size = j, n
			}
		}
		if idx < 0 || size < 800 {
			break
		}
		msgs[idx] = shrinkMessage(msgs[idx], size/2)
	}
	for len(msgs) > 1 && estimateMessages(msgs) > budget {
		msgs = msgs[1:]
	}
	return msgs
}

func messageTextLen(m message.Message) int {
	n := 0
	for _, p := range m.Parts {
		switch v := p.(type) {
		case message.TextContent:
			n += len(v.Text)
		case message.ToolResult:
			n += len(v.Content)
		}
	}
	return n
}

func shrinkMessage(m message.Message, limit int) message.Message {
	done := false
	return mapParts(m, func(p message.ContentPart) message.ContentPart {
		switch v := p.(type) {
		case message.TextContent:
			if !done && len(v.Text) > limit {
				done = true
				v.Text = truncateMiddle(v.Text, limit)
			}
			return v
		case message.ToolResult:
			if !done && len(v.Content) > limit {
				done = true
				v.Content = truncateMiddle(v.Content, limit)
			}
			return v
		}
		return p
	})
}

// tailStart returns the index where the verbatim tail begins: the longest
// suffix that fits in tailBudget, moved back so it never starts with a tool
// result (which would be separated from its tool call).
func tailStart(msgs []message.Message, tailBudget int64) int {
	var sum int64
	i := len(msgs)
	for i > 1 {
		n := estimateMessage(msgs[i-1])
		if sum+n > tailBudget && i < len(msgs) {
			break
		}
		sum += n
		i--
	}
	for i > 0 && i < len(msgs) && msgs[i].Role == message.Tool {
		i--
	}
	// Always keep the final message(s); never cut the very last user request.
	if i >= len(msgs) {
		i = len(msgs) - 1
	}
	return i
}

func (a *agent) applyCachedSummary(sessionID string, msgs []message.Message) []message.Message {
	v, ok := a.ctxMgr.summaries.Load(sessionID)
	if !ok {
		return msgs
	}
	cs := v.(cachedSummary)
	for i, m := range msgs {
		if m.ID == cs.lastID {
			return withSummary(cs.summary, msgs[i+1:])
		}
	}
	return msgs
}

// transcript renders messages as plain text for the summarizer. Rendering as
// text avoids sending tool calls without matching results.
func transcript(msgs []message.Message, perToolResult int) string {
	var b strings.Builder
	for _, m := range msgs {
		switch m.Role {
		case message.User:
			b.WriteString("USER: " + m.Content().String() + "\n\n")
		case message.Assistant:
			if t := m.Content().String(); t != "" {
				b.WriteString("ASSISTANT: " + t + "\n")
			}
			for _, c := range m.ToolCalls() {
				b.WriteString("ASSISTANT CALLED TOOL " + c.Name + " " + truncateMiddle(c.Input, 500) + "\n")
			}
			b.WriteString("\n")
		case message.Tool:
			for _, r := range m.ToolResults() {
				b.WriteString("TOOL RESULT: " + truncateMiddle(r.Content, perToolResult) + "\n")
			}
			b.WriteString("\n")
		}
	}
	return b.String()
}

// transcriptTail returns about maxChars of the most recent part of the transcript.
func transcriptTail(msgs []message.Message, maxChars int) string {
	t := transcript(msgs, 600)
	if maxChars <= 0 || len(t) <= maxChars {
		return t
	}
	t = t[len(t)-maxChars:]
	for len(t) > 0 && !utf8.ValidString(t) {
		t = t[1:]
	}
	return "[...]\n" + t
}

const summarizeInstruction = "Summarize the conversation above so that work can continue from your summary alone. Keep: the user's goal and constraints, decisions made, files that were read or changed (with paths), commands run and their important results, errors still unresolved, and what remains to be done. Be concise (under 400 words) and factual. Do not call tools."

// summarizeMessages produces a summary of msgs with the summarizer model. The
// input is cut to fit the summarizer's own window, so summarizing can never
// itself overflow.
func (a *agent) summarizeMessages(ctx context.Context, msgs []message.Message, budget int64) (string, error) {
	p := a.summarizeProvider
	if p == nil {
		p = a.provider
	}
	window := models.EffectiveContextWindow(p.Model())
	maxIn := int64(24000)
	if window > 0 {
		maxIn = max(1000, window*6/10-1500)
	}
	text := transcriptTail(msgs, int(maxIn)*3)
	sctx, cancel := context.WithTimeout(ctx, 4*time.Minute)
	defer cancel()
	resp, err := p.SendMessages(sctx, []message.Message{
		textMessage(message.User, "Here is a conversation between a user and a coding assistant:\n\n"+text+"\n\n"+summarizeInstruction),
	}, nil)
	if err != nil {
		return "", err
	}
	s := strings.TrimSpace(resp.Content)
	if s == "" {
		return "", fmt.Errorf("the model returned an empty summary")
	}
	// Keep the summary small enough to be useful as context.
	return truncateMiddle(s, int(max(2000, min(budget/3*3, 12000)))), nil
}

// probeLocalContext asks the local server (once per model) which context size
// it really runs with, and records it. Ollama in particular silently cuts
// prompts to its num_ctx, which used to make long sessions "forget" the
// system prompt and the beginning of the conversation.
func (a *agent) probeLocalContext(ctx context.Context) {
	model := a.provider.Model()
	if model.Provider != models.ProviderLocal {
		return
	}
	if _, done := a.ctxMgr.probed.LoadOrStore(model.ID, true); done {
		return
	}
	a.refreshLocalContext(ctx)
}

func (a *agent) refreshLocalContext(ctx context.Context) {
	model := a.provider.Model()
	if model.Provider != models.ProviderLocal {
		return
	}
	settings, ok := config.LocalProviderSettings()
	if !ok {
		return
	}
	ms := settings.ForModel(strings.TrimPrefix(string(model.ID), models.LocalModelPrefix))
	probed, err := models.ProbeLocalContext(ctx, ms, model.APIModel)
	if err != nil {
		logging.Debug("could not probe local context size", "error", err)
		return
	}
	if probed <= 0 {
		return
	}
	effective := probed
	if ms.ContextWindow > 0 && ms.ContextWindow < probed {
		effective = ms.ContextWindow
	}
	if effective != models.EffectiveContextWindow(model) {
		logging.InfoPersist(fmt.Sprintf("Local server runs %s with a %d-token context window.", model.APIModel, probed))
	}
	models.SetEffectiveContextWindow(model.ID, effective)
}

// checkTruncation notices servers that cut the prompt: the token count they
// report is far below what we sent.
func (a *agent) checkTruncation(ctx context.Context, sentEstimate int64, usage provider.TokenUsage) {
	if a.provider.Model().Provider != models.ProviderLocal {
		return
	}
	reported := usage.InputTokens + usage.CacheReadTokens
	if reported <= 0 || sentEstimate < 3000 || sentEstimate < reported*9/5 {
		return
	}
	logging.WarnPersist(fmt.Sprintf("The model server seems to have cut the prompt (sent about %d tokens, server counted %d). Its context window is smaller than assumed: for Ollama set OLLAMA_CONTEXT_LENGTH or contextWindow in .opencode.json.", sentEstimate, reported))
	a.refreshLocalContext(ctx)
}

const (
	// maxNudges bounds consecutive automatic "continue" repairs per task step.
	maxNudges = 2

	nudgeEmpty = "You did not give an answer or a valid tool call. Continue with the task: call the next tool now, or give the final answer if you are done."
)

// unfinishedNudge decides whether a local model's reply that ended the turn
// without a tool call is really unfinished, and returns what to tell it.
// Local models often stop after hitting the output limit, after a tool call
// the server could not parse, or after announcing "Now I will:" and nothing more.
func unfinishedNudge(m message.Message) string {
	text := strings.TrimSpace(m.Content().String())
	switch {
	case m.FinishReason() == message.FinishReasonMaxTokens:
		return "Your reply was cut off by the output length limit. Continue exactly where you stopped, in smaller steps (for example write large files in several smaller edits)."
	case strings.Contains(text, "<tool_call>") || strings.Contains(text, "<function=") || strings.Contains(text, "</tool_call>"):
		return "Your tool call could not be parsed, so nothing was run. Call the tool again with valid JSON arguments."
	case strings.HasSuffix(text, ":") && len(m.ToolCalls()) == 0:
		return "You announced a next step but did not do it. Do it now using the tools, then continue until the task is complete."
	}
	return ""
}
