package provider

import (
	"errors"
	"strings"

	"github.com/opencode-ai/opencode/internal/message"
)

// ErrContextLength is wrapped by errors returned when the prompt does not fit
// into the model's context window. The agent reacts by compacting history.
var ErrContextLength = errors.New("context length exceeded")

// ErrEmptyReply is wrapped by errors returned when a local model finished
// without any answer or tool call (for example it only "thought", or its
// malformed tool call was dropped by the server). The agent repairs this by
// asking the model to continue instead of ending the turn.
var ErrEmptyReply = errors.New("the model returned no answer")

var contextLengthMarkers = []string{
	"context_length_exceeded",
	"context length",
	"context window",
	"context size",
	"maximum context",
	"prompt is too long",
	"input is too long",
	"too many tokens",
	"exceeds the model's",
	"reduce the length of the messages",
	"n_ctx",
	"max_model_len",
	"token limit",
}

// IsContextLengthError reports whether err (from any provider) says the
// request was too large for the model.
func IsContextLengthError(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, ErrContextLength) {
		return true
	}
	return matchesContextLength(err.Error())
}

func matchesContextLength(msg string) bool {
	msg = strings.ToLower(msg)
	if strings.Contains(msg, "per minute") || strings.Contains(msg, "rate limit") {
		return false
	}
	for _, m := range contextLengthMarkers {
		if strings.Contains(msg, m) {
			return true
		}
	}
	return false
}

// isToolsUnsupported detects the error local servers return when a model has
// no tool-calling support, e.g. Ollama: "registry.ollama.ai/library/x does not
// support tools".
func isToolsUnsupported(msg string) bool {
	msg = strings.ToLower(msg)
	if strings.Contains(msg, "does not support tools") || strings.Contains(msg, "doesn't support tools") {
		return true
	}
	return strings.Contains(msg, "tool") &&
		(strings.Contains(msg, "not support") || strings.Contains(msg, "unsupported") || strings.Contains(msg, "not implemented"))
}

// sanitizeToolPairs makes the history valid for strict servers:
//   - every assistant tool call gets a result (interrupted turns leave
//     orphaned calls, which makes OpenAI-style servers answer HTTP 400 forever);
//   - tool results without a matching call are dropped;
//   - assistant messages with nothing in them are dropped.
func sanitizeToolPairs(messages []message.Message) []message.Message {
	out := make([]message.Message, 0, len(messages))
	pending := map[string]string{} // tool call id -> name
	flush := func() {
		if len(pending) == 0 {
			return
		}
		parts := make([]message.ContentPart, 0, len(pending))
		for id, name := range pending {
			parts = append(parts, message.ToolResult{
				ToolCallID: id,
				Name:       name,
				Content:    "Tool execution was interrupted before it produced a result.",
				IsError:    true,
			})
		}
		out = append(out, message.Message{Role: message.Tool, Parts: parts})
		pending = map[string]string{}
	}
	for _, msg := range messages {
		switch msg.Role {
		case message.Assistant:
			flush()
			calls := msg.ToolCalls()
			if len(calls) == 0 && msg.Content().String() == "" {
				continue
			}
			for _, c := range calls {
				pending[c.ID] = c.Name
			}
			out = append(out, msg)
		case message.Tool:
			var kept []message.ContentPart
			for _, r := range msg.ToolResults() {
				if _, ok := pending[r.ToolCallID]; ok {
					delete(pending, r.ToolCallID)
					kept = append(kept, r)
				}
			}
			if len(kept) > 0 {
				m := msg
				m.Parts = kept
				out = append(out, m)
			}
		default:
			flush()
			out = append(out, msg)
		}
	}
	flush()
	return out
}
