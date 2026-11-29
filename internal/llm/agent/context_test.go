package agent

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/opencode-ai/opencode/internal/llm/models"
	"github.com/opencode-ai/opencode/internal/llm/provider"
	"github.com/opencode-ai/opencode/internal/llm/tools"
	"github.com/opencode-ai/opencode/internal/message"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type fakeProvider struct {
	model     models.Model
	summaries int
	reply     string
	lastInput string
}

func (f *fakeProvider) Model() models.Model { return f.model }
func (f *fakeProvider) SendMessages(ctx context.Context, msgs []message.Message, _ []tools.BaseTool) (*provider.ProviderResponse, error) {
	f.summaries++
	if len(msgs) > 0 {
		f.lastInput = msgs[0].Content().String()
	}
	return &provider.ProviderResponse{Content: f.reply}, nil
}
func (f *fakeProvider) StreamResponse(ctx context.Context, msgs []message.Message, _ []tools.BaseTool) <-chan provider.ProviderEvent {
	ch := make(chan provider.ProviderEvent)
	close(ch)
	return ch
}

func newTestAgent(window int64, fp *fakeProvider) *agent {
	fp.model = models.Model{ID: "local.agenttest", Provider: models.ProviderLocal, ContextWindow: window, DefaultMaxTokens: 512}
	models.SetEffectiveContextWindow(fp.model.ID, window)
	return &agent{provider: fp, summarizeProvider: fp}
}

func msg(id string, role message.MessageRole, parts ...message.ContentPart) message.Message {
	return message.Message{ID: id, Role: role, Parts: parts}
}
func text(s string) message.ContentPart { return message.TextContent{Text: s} }

// conversation builds n rounds of user -> assistant(tool call) -> tool result -> assistant.
func conversation(n, resultSize int) []message.Message {
	var out []message.Message
	for i := 0; i < n; i++ {
		id := fmt.Sprintf("c%d", i)
		out = append(out,
			msg(fmt.Sprintf("u%d", i), message.User, text(fmt.Sprintf("request %d", i))),
			msg(fmt.Sprintf("a%d", i), message.Assistant, message.ToolCall{ID: id, Name: "view", Input: `{"file_path":"x"}`}),
			msg(fmt.Sprintf("t%d", i), message.Tool, message.ToolResult{ToolCallID: id, Name: "view", Content: strings.Repeat("line of output\n", resultSize/15)}),
			msg(fmt.Sprintf("r%d", i), message.Assistant, text(fmt.Sprintf("done %d", i))),
		)
	}
	return out
}

func TestMaxToolResultCharsScalesWithWindow(t *testing.T) {
	assert.Equal(t, 4000, maxToolResultChars(2048))
	assert.Equal(t, 16384/6*3, maxToolResultChars(16384))
	assert.Equal(t, 60000, maxToolResultChars(1_000_000))
	assert.Equal(t, 30000, maxToolResultChars(0))
}

func TestTruncateMiddle(t *testing.T) {
	assert.Equal(t, "short", truncateMiddle("short", 100))
	s := "HEAD" + strings.Repeat("é", 20000) + "TAIL"
	out := truncateMiddle(s, 5000)
	assert.LessOrEqual(t, len(out), 5000)
	assert.True(t, utf8.ValidString(out), "must not cut a multi-byte character")
	assert.True(t, strings.HasPrefix(out, "HEAD"))
	assert.True(t, strings.HasSuffix(out, "TAIL"))
	assert.Contains(t, out, "truncated")
}

func TestCapToolResults(t *testing.T) {
	msgs := conversation(1, 30000)
	out := capToolResults(msgs, 4000)
	assert.LessOrEqual(t, len(out[2].ToolResults()[0].Content), 4000)
	assert.Greater(t, len(msgs[2].ToolResults()[0].Content), 4000, "input is not modified")
}

func TestTailStartNeverSplitsToolPair(t *testing.T) {
	msgs := conversation(5, 3000)
	for budget := int64(10); budget < 5000; budget += 37 {
		i := tailStart(msgs, budget)
		require.Less(t, i, len(msgs))
		assert.NotEqual(t, message.Tool, msgs[i].Role, "budget %d starts with a tool result", budget)
	}
}

func TestFitHistoryLeavesSmallConversationsAlone(t *testing.T) {
	fp := &fakeProvider{reply: "SUMMARY"}
	a := newTestAgent(32768, fp)
	msgs := conversation(2, 500)
	out := a.fitHistory(context.Background(), "s", msgs, 1)
	assert.Len(t, out, len(msgs))
	assert.Equal(t, 0, fp.summaries)
}

func TestFitHistorySummarizesAndCaches(t *testing.T) {
	fp := &fakeProvider{reply: "SUMMARY OF EARLIER WORK"}
	a := newTestAgent(8192, fp)
	msgs := conversation(12, 6000)
	budget := a.inputBudget()
	require.Greater(t, estimateMessages(msgs), budget)

	out := a.fitHistory(context.Background(), "sess", msgs, 1)
	assert.LessOrEqual(t, estimateMessages(out), budget)
	assert.Equal(t, 1, fp.summaries)
	assert.Contains(t, out[0].Content().String(), "SUMMARY OF EARLIER WORK")
	// the newest message is always kept verbatim
	assert.Equal(t, msgs[len(msgs)-1].ID, out[len(out)-1].ID)
	// never begins the real history with an orphan tool result
	for _, m := range out[1:2] {
		assert.NotEqual(t, message.Tool, m.Role)
	}

	// second call for the same session reuses the cached summary: no new request
	out2 := a.fitHistory(context.Background(), "sess", msgs, 1)
	assert.Equal(t, 1, fp.summaries, "summary must be cached")
	assert.LessOrEqual(t, estimateMessages(out2), budget)
}

func TestFitHistoryShrinkFactor(t *testing.T) {
	fp := &fakeProvider{reply: "S"}
	a := newTestAgent(16384, fp)
	msgs := conversation(10, 3000)
	big := a.fitHistory(context.Background(), "a", msgs, 1)
	small := a.fitHistory(context.Background(), "b", msgs, 0.35)
	assert.LessOrEqual(t, estimateMessages(small), int64(float64(a.inputBudget())*0.35)+200)
	assert.LessOrEqual(t, estimateMessages(small), estimateMessages(big))
}

func TestFitHistorySummaryFailureFallsBackToDropping(t *testing.T) {
	fp := &fakeProvider{reply: ""} // empty summary => error
	a := newTestAgent(8192, fp)
	msgs := conversation(12, 6000)
	out := a.fitHistory(context.Background(), "s2", msgs, 1)
	assert.LessOrEqual(t, estimateMessages(out), a.inputBudget())
	assert.Contains(t, out[0].Content().String(), "dropped")
}

func TestFitHistoryHugeSingleMessage(t *testing.T) {
	fp := &fakeProvider{reply: "S"}
	a := newTestAgent(4096, fp)
	msgs := []message.Message{msg("u", message.User, text(strings.Repeat("x ", 100000)))}
	out := a.fitHistory(context.Background(), "s3", msgs, 1)
	require.Len(t, out, 1)
	assert.LessOrEqual(t, estimateMessages(out), a.inputBudget())
}

func TestUnfinishedNudge(t *testing.T) {
	done := msg("a", message.Assistant, text("All done, I changed main.go."))
	assert.Equal(t, "", unfinishedNudge(done))

	cut := msg("a", message.Assistant, text("partial"))
	cut.AddFinish(message.FinishReasonMaxTokens)
	assert.Contains(t, unfinishedNudge(cut), "cut off")

	bad := msg("a", message.Assistant, text(`<tool_call>{"name": "view", "arguments": {`))
	assert.Contains(t, unfinishedNudge(bad), "could not be parsed")

	announce := msg("a", message.Assistant, text("Now I will update the files:"))
	assert.Contains(t, unfinishedNudge(announce), "announced")
}
