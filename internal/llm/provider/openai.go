package provider

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"

	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
	"github.com/openai/openai-go/shared"
	"github.com/opencode-ai/opencode/internal/config"
	"github.com/opencode-ai/opencode/internal/llm/models"
	"github.com/opencode-ai/opencode/internal/llm/tokens"
	"github.com/opencode-ai/opencode/internal/llm/tools"
	"github.com/opencode-ai/opencode/internal/logging"
	"github.com/opencode-ai/opencode/internal/message"
)

type openaiOptions struct {
	baseURL         string
	disableCache    bool
	reasoningEffort string
	extraHeaders    map[string]string
	// local marks an OpenAI-compatible local server (Ollama, llama.cpp, ...).
	local           bool
	disableThinking bool
}

type OpenAIOption func(*openaiOptions)

type openaiClient struct {
	providerOptions providerClientOptions
	options         openaiOptions
	client          openai.Client
	toolsDisabled   atomicBool
}

type OpenAIClient ProviderClient

func newOpenAIClient(opts providerClientOptions) OpenAIClient {
	openaiOpts := openaiOptions{
		reasoningEffort: "medium",
	}
	for _, o := range opts.openaiOptions {
		o(&openaiOpts)
	}

	openaiClientOptions := []option.RequestOption{}
	if opts.apiKey != "" {
		openaiClientOptions = append(openaiClientOptions, option.WithAPIKey(opts.apiKey))
	}
	if openaiOpts.baseURL != "" {
		openaiClientOptions = append(openaiClientOptions, option.WithBaseURL(openaiOpts.baseURL))
	}

	if openaiOpts.extraHeaders != nil {
		for key, value := range openaiOpts.extraHeaders {
			openaiClientOptions = append(openaiClientOptions, option.WithHeader(key, value))
		}
	}
	if openaiOpts.local {
		// Fail fast when nothing listens, but never time out a slow model:
		// CPU inference can take minutes before the first token.
		transport := http.DefaultTransport.(*http.Transport).Clone()
		transport.DialContext = (&net.Dialer{Timeout: 10 * time.Second, KeepAlive: 30 * time.Second}).DialContext
		openaiClientOptions = append(openaiClientOptions,
			option.WithHTTPClient(&http.Client{Transport: transport}),
			option.WithMaxRetries(0), // we do our own, smarter retries
		)
	}

	client := openai.NewClient(openaiClientOptions...)
	c := &openaiClient{
		providerOptions: opts,
		options:         openaiOpts,
		client:          client,
	}
	if openaiOpts.local {
		if ok, known := models.LocalToolSupport(opts.model.ID); known && !ok {
			c.toolsDisabled.Store(true)
		}
	}
	return c
}

func (o *openaiClient) convertMessages(messages []message.Message) (openaiMessages []openai.ChatCompletionMessageParamUnion) {
	// Add system message first
	openaiMessages = append(openaiMessages, openai.SystemMessage(o.providerOptions.systemMessage))

	for _, msg := range messages {
		switch msg.Role {
		case message.User:
			var content []openai.ChatCompletionContentPartUnionParam
			textBlock := openai.ChatCompletionContentPartTextParam{Text: msg.Content().String()}
			content = append(content, openai.ChatCompletionContentPartUnionParam{OfText: &textBlock})
			for _, binaryContent := range msg.BinaryContent() {
				imageURL := openai.ChatCompletionContentPartImageImageURLParam{URL: binaryContent.String(models.ProviderOpenAI)}
				imageBlock := openai.ChatCompletionContentPartImageParam{ImageURL: imageURL}

				content = append(content, openai.ChatCompletionContentPartUnionParam{OfImageURL: &imageBlock})
			}

			openaiMessages = append(openaiMessages, openai.UserMessage(content))

		case message.Assistant:
			assistantMsg := openai.ChatCompletionAssistantMessageParam{
				Role: "assistant",
			}

			if msg.Content().String() != "" {
				assistantMsg.Content = openai.ChatCompletionAssistantMessageParamContentUnion{
					OfString: openai.String(msg.Content().String()),
				}
			}

			if len(msg.ToolCalls()) > 0 {
				assistantMsg.ToolCalls = make([]openai.ChatCompletionMessageToolCallParam, len(msg.ToolCalls()))
				for i, call := range msg.ToolCalls() {
					args := call.Input
					if strings.TrimSpace(args) == "" {
						args = "{}"
					}
					assistantMsg.ToolCalls[i] = openai.ChatCompletionMessageToolCallParam{
						ID:   call.ID,
						Type: "function",
						Function: openai.ChatCompletionMessageToolCallFunctionParam{
							Name:      call.Name,
							Arguments: args,
						},
					}
				}
			}

			openaiMessages = append(openaiMessages, openai.ChatCompletionMessageParamUnion{
				OfAssistant: &assistantMsg,
			})

		case message.Tool:
			for _, result := range msg.ToolResults() {
				content := result.Content
				if strings.TrimSpace(content) == "" {
					content = "(no output)" // some servers reject empty tool messages
				}
				openaiMessages = append(openaiMessages,
					openai.ToolMessage(content, result.ToolCallID),
				)
			}
		}
	}

	return
}

// localToolDescriptionLimit keeps tool definitions small for local models:
// the full descriptions cost thousands of tokens, which on a 4-8k window
// pushes the actual conversation out of the context.
const localToolDescriptionLimit = 600

func shortenDescription(desc string, limit int) string {
	if len(desc) <= limit {
		return desc
	}
	cut := desc[:limit]
	if i := strings.LastIndex(cut, "\n\n"); i > limit/3 {
		return strings.TrimSpace(cut[:i])
	}
	if i := strings.LastIndex(cut, ". "); i > limit/3 {
		return strings.TrimSpace(cut[:i+1])
	}
	return strings.TrimSpace(cut) + "..."
}

func (o *openaiClient) convertTools(tools []tools.BaseTool) []openai.ChatCompletionToolParam {
	openaiTools := make([]openai.ChatCompletionToolParam, len(tools))

	for i, tool := range tools {
		info := tool.Info()
		desc := info.Description
		if o.options.local {
			desc = shortenDescription(desc, localToolDescriptionLimit)
		}
		openaiTools[i] = openai.ChatCompletionToolParam{
			Function: openai.FunctionDefinitionParam{
				Name:        info.Name,
				Description: openai.String(desc),
				Parameters: openai.FunctionParameters{
					"type":       "object",
					"properties": info.Parameters,
					"required":   info.Required,
				},
			},
		}
	}

	return openaiTools
}

func (o *openaiClient) finishReason(reason string) message.FinishReason {
	switch reason {
	case "stop":
		return message.FinishReasonEndTurn
	case "length":
		return message.FinishReasonMaxTokens
	case "tool_calls", "function_call":
		return message.FinishReasonToolUse
	default:
		return message.FinishReasonUnknown
	}
}

func (o *openaiClient) requestOptions() []option.RequestOption {
	if o.options.local && o.options.disableThinking {
		return []option.RequestOption{option.WithJSONSet("chat_template_kwargs.enable_thinking", false)}
	}
	return nil
}

func (o *openaiClient) preparedParams(messages []openai.ChatCompletionMessageParamUnion, tools []openai.ChatCompletionToolParam) openai.ChatCompletionNewParams {
	params := openai.ChatCompletionNewParams{
		Model:    openai.ChatModel(o.providerOptions.model.APIModel),
		Messages: messages,
	}
	if len(tools) > 0 && !o.toolsDisabled.Load() {
		params.Tools = tools
	}
	if o.options.local && o.options.disableThinking {
		// Ollama understands reasoning_effort "none"; llama.cpp / vLLM read
		// chat_template_kwargs. Servers ignore the one they do not know.
		params.ReasoningEffort = shared.ReasoningEffort("none")
	}

	if o.providerOptions.model.CanReason == true && !o.options.local {
		params.MaxCompletionTokens = openai.Int(o.providerOptions.maxTokens)
		switch o.options.reasoningEffort {
		case "low":
			params.ReasoningEffort = shared.ReasoningEffortLow
		case "medium":
			params.ReasoningEffort = shared.ReasoningEffortMedium
		case "high":
			params.ReasoningEffort = shared.ReasoningEffortHigh
		default:
			params.ReasoningEffort = shared.ReasoningEffortMedium
		}
	} else if o.providerOptions.maxTokens > 0 {
		params.MaxTokens = openai.Int(o.providerOptions.maxTokens)
	}

	return params
}

// apiError is what callers see for failed requests: a short message instead
// of the SDK's dump of the whole HTTP exchange.
type apiError struct {
	msg    string
	status int
	err    error
}

func (e *apiError) Error() string {
	if e.status != 0 {
		return fmt.Sprintf("%s (HTTP %d)", e.msg, e.status)
	}
	return e.msg
}
func (e *apiError) Unwrap() error { return e.err }

func apiMessage(err error) (msg string, status int) {
	var apierr *openai.Error
	if errors.As(err, &apierr) {
		m := apierr.Message
		if m == "" {
			m = strings.TrimSpace(apierr.RawJSON())
		}
		if m == "" {
			m = http.StatusText(apierr.StatusCode)
		}
		return m, apierr.StatusCode
	}
	return err.Error(), 0
}

// handleError decides what to do after a failed request. It returns retry
// with a wait time, or the final error to report.
func (o *openaiClient) handleError(ctx context.Context, attempts int, err error, emitted bool) (retry bool, wait time.Duration, final error) {
	if ctx.Err() != nil {
		return false, 0, ctx.Err()
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) && ctx.Err() != nil {
		return false, 0, err
	}
	msg, status := apiMessage(err)

	// A model without tool support: drop the tools and try again, once.
	if o.options.local && !o.toolsDisabled.Load() && status == http.StatusBadRequest && isToolsUnsupported(msg) {
		o.toolsDisabled.Store(true)
		models.SetLocalToolSupport(o.providerOptions.model.ID, false)
		logging.WarnPersist(fmt.Sprintf("Model %s does not support tool calling; continuing as a plain chat without tools (it cannot edit files or run commands).", o.providerOptions.model.APIModel))
		return true, 0, nil
	}

	if matchesContextLength(msg) && status != http.StatusTooManyRequests {
		return false, 0, fmt.Errorf("%w: %s", ErrContextLength, msg)
	}

	if o.options.local {
		var apierr *openai.Error
		if !errors.As(err, &apierr) {
			if strings.Contains(err.Error(), "received error while streaming") {
				return false, 0, &apiError{msg: msg, err: err}
			}
			return false, 0, models.ExplainLocalError(o.options.baseURL, err)
		}
	}

	var apierr *openai.Error
	if !errors.As(err, &apierr) {
		return false, 0, err
	}
	final = &apiError{msg: msg, status: status, err: err}
	if emitted {
		return false, 0, final // content was already shown; retrying would duplicate it
	}

	switch status {
	case http.StatusTooManyRequests, http.StatusInternalServerError, http.StatusBadGateway,
		http.StatusServiceUnavailable, http.StatusGatewayTimeout:
	default:
		return false, 0, final
	}

	limit := maxRetries
	base := 2 * time.Second
	if o.options.local {
		limit = 2 // a failing local server will not fix itself in 8 minutes
		base = time.Second
	}
	if attempts > limit {
		return false, 0, fmt.Errorf("giving up after %d retries: %w", limit, final)
	}
	wait = base * time.Duration(1<<(attempts-1))
	wait += wait / 5
	if apierr.Response != nil {
		if v := apierr.Response.Header.Get("Retry-After"); v != "" {
			var secs int
			if _, serr := fmt.Sscanf(v, "%d", &secs); serr == nil && secs >= 0 {
				wait = time.Duration(secs) * time.Second
			}
		}
	}
	return true, wait, nil
}

func sleepCtx(ctx context.Context, d time.Duration) bool {
	if d <= 0 {
		return ctx.Err() == nil
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-t.C:
		return true
	}
}

func (o *openaiClient) send(ctx context.Context, messages []message.Message, tools []tools.BaseTool) (response *ProviderResponse, err error) {
	converted := o.convertMessages(messages)
	convertedTools := o.convertTools(tools)
	cfg := config.Get()
	attempts := 0
	for {
		attempts++
		params := o.preparedParams(converted, convertedTools)
		if cfg != nil && cfg.Debug {
			jsonData, _ := json.Marshal(params)
			logging.Debug("Prepared messages", "messages", string(jsonData))
		}
		openaiResponse, err := o.client.Chat.Completions.New(ctx, params, o.requestOptions()...)
		if err != nil {
			retry, after, final := o.handleError(ctx, attempts, err, false)
			if retry {
				if after > 0 {
					logging.WarnPersist(fmt.Sprintf("Retrying... attempt %d", attempts), logging.PersistTimeArg, after+100*time.Millisecond)
				}
				if !sleepCtx(ctx, after) {
					return nil, ctx.Err()
				}
				continue
			}
			return nil, final
		}
		if len(openaiResponse.Choices) == 0 {
			return nil, fmt.Errorf("the model server returned an empty response (no choices)")
		}

		content := openaiResponse.Choices[0].Message.Content
		if o.options.local {
			content = stripThinking(content)
		}
		toolCalls := o.toolCalls(*openaiResponse)
		finishReason := o.finishReason(string(openaiResponse.Choices[0].FinishReason))

		if len(toolCalls) == 0 && len(tools) > 0 {
			toolCalls = o.toolCallsFromText(content, tools)
		}
		if len(toolCalls) > 0 {
			finishReason = message.FinishReasonToolUse
		}
		usage := o.usage(*openaiResponse)
		if o.options.local && usage.InputTokens == 0 && usage.CacheReadTokens == 0 {
			usage.InputTokens = estimateParamsTokens(params)
			usage.OutputTokens = tokens.Estimate(content)
		}

		return &ProviderResponse{
			Content:      content,
			ToolCalls:    toolCalls,
			Usage:        usage,
			FinishReason: finishReason,
		}, nil
	}
}

func estimateParamsTokens(params openai.ChatCompletionNewParams) int64 {
	data, err := json.Marshal(params)
	if err != nil {
		return 0
	}
	return tokens.Estimate(string(data))
}

// toolAccumulator assembles streamed tool-call fragments. It does not trust
// the "index" field: some local servers send every call with index 0 or no
// id at all, which makes the SDK's accumulator merge separate calls into one.
type toolAccumulator struct {
	calls   []*message.ToolCall
	byIndex map[int64]*message.ToolCall
	byID    map[string]*message.ToolCall
}

func newToolAccumulator() *toolAccumulator {
	return &toolAccumulator{byIndex: map[int64]*message.ToolCall{}, byID: map[string]*message.ToolCall{}}
}

func (t *toolAccumulator) add(d openai.ChatCompletionChunkChoiceDeltaToolCall) {
	var call *message.ToolCall
	switch {
	case d.ID != "":
		call = t.byID[d.ID]
	default:
		call = t.byIndex[d.Index]
		// A fresh name on a call that already has one means a new call.
		if call != nil && d.Function.Name != "" && call.Name != "" && call.Input != "" && strings.HasSuffix(strings.TrimSpace(call.Input), "}") {
			call = nil
		}
	}
	if call == nil {
		call = &message.ToolCall{ID: d.ID, Type: "function"}
		t.calls = append(t.calls, call)
		if d.ID != "" {
			t.byID[d.ID] = call
		}
	}
	t.byIndex[d.Index] = call
	if d.Function.Name != "" && !strings.HasSuffix(call.Name, d.Function.Name) {
		call.Name += d.Function.Name
	}
	call.Input += d.Function.Arguments
}

func (t *toolAccumulator) result() []message.ToolCall {
	var out []message.ToolCall
	for i, c := range t.calls {
		if c.Name == "" {
			continue
		}
		call := *c
		if call.ID == "" {
			call.ID = fmt.Sprintf("call_%d_%d", time.Now().UnixNano(), i)
		}
		if strings.TrimSpace(call.Input) == "" {
			call.Input = "{}"
		}
		call.Finished = true
		out = append(out, call)
	}
	return out
}

func deltaReasoning(d openai.ChatCompletionChunkChoiceDelta) string {
	for _, key := range []string{"reasoning_content", "reasoning"} {
		if f, ok := d.JSON.ExtraFields[key]; ok {
			var s string
			if json.Unmarshal([]byte(f.Raw()), &s) == nil && s != "" {
				return s
			}
		}
	}
	return ""
}

func (o *openaiClient) stream(ctx context.Context, messages []message.Message, tools []tools.BaseTool) <-chan ProviderEvent {
	converted := o.convertMessages(messages)
	convertedTools := o.convertTools(tools)
	cfg := config.Get()

	eventChan := make(chan ProviderEvent)

	go func() {
		defer close(eventChan)
		defer logging.RecoverPanic("openai.stream", func() {
			select {
			case eventChan <- ProviderEvent{Type: EventError, Error: fmt.Errorf("internal error while reading the model response")}:
			case <-ctx.Done():
			}
		})
		emit := func(ev ProviderEvent) bool {
			select {
			case eventChan <- ev:
				return true
			case <-ctx.Done():
				return false
			}
		}

		attempts := 0
		for {
			attempts++
			params := o.preparedParams(converted, convertedTools)
			params.StreamOptions = openai.ChatCompletionStreamOptionsParam{
				IncludeUsage: openai.Bool(true),
			}
			if cfg != nil && cfg.Debug {
				jsonData, _ := json.Marshal(params)
				logging.Debug("Prepared messages", "messages", string(jsonData))
			}

			openaiStream := o.client.Chat.Completions.NewStreaming(ctx, params, o.requestOptions()...)

			emitted := false
			var content strings.Builder
			var splitter thinkSplitter
			emitText := func(c, th string) bool {
				if th != "" {
					emitted = true
					if !emit(ProviderEvent{Type: EventThinkingDelta, Content: th}) {
						return false
					}
				}
				if c != "" {
					emitted = true
					content.WriteString(c)
					if !emit(ProviderEvent{Type: EventContentDelta, Content: c}) {
						return false
					}
				}
				return true
			}
			acc := newToolAccumulator()
			var usage openai.CompletionUsage
			haveUsage := false
			finish := ""

			for openaiStream.Next() {
				chunk := openaiStream.Current()
				if chunk.Usage.TotalTokens > 0 || chunk.Usage.PromptTokens > 0 {
					usage = chunk.Usage
					haveUsage = true
				}
				for _, choice := range chunk.Choices {
					if r := deltaReasoning(choice.Delta); r != "" {
						emitted = true
						if !emit(ProviderEvent{Type: EventThinkingDelta, Content: r}) {
							openaiStream.Close()
							return
						}
					}
					if choice.Delta.Content != "" {
						c, th := choice.Delta.Content, ""
						if o.options.local {
							c, th = splitter.feed(choice.Delta.Content)
						}
						if !emitText(c, th) {
							openaiStream.Close()
							return
						}
					}
					for _, tc := range choice.Delta.ToolCalls {
						emitted = true
						acc.add(tc)
					}
					if choice.FinishReason != "" {
						finish = string(choice.FinishReason)
					}
				}
			}

			err := openaiStream.Err()
			openaiStream.Close()
			if o.options.local {
				if c, th := splitter.flush(); !emitText(c, th) {
					return
				}
			}
			if err == nil || errors.Is(err, io.EOF) {
				toolCalls := acc.result()
				if len(toolCalls) == 0 && len(tools) > 0 {
					toolCalls = o.toolCallsFromText(content.String(), tools)
				}
				if o.options.local && len(toolCalls) == 0 && strings.TrimSpace(content.String()) == "" && (finish != "" || haveUsage) {
					// The server answered but there is nothing to show. Without
					// this the user just sees an empty reply and no hint why.
					hint := "The model returned an empty reply."
					if finish == "length" {
						hint = "The model ran out of reply tokens (maxTokens) before it wrote an answer, most likely while thinking. Raise maxTokens, or set \"disableThinking\": true for this provider."
					} else if len(tools) > 0 {
						hint += " With tools enabled this usually means the model cannot produce valid tool calls (the server drops the malformed call). Try a larger or tool-capable model, or set LOCAL_TOOLS=false."
					}
					emit(ProviderEvent{Type: EventError, Error: fmt.Errorf("%w. %s", ErrEmptyReply, hint)})
					return
				}
				if !emitted && len(toolCalls) == 0 && finish == "" && !haveUsage {
					err = fmt.Errorf("the model server closed the stream without sending anything")
				} else {
					finishReason := o.finishReason(finish)
					if len(toolCalls) > 0 {
						finishReason = message.FinishReasonToolUse
					}
					u := TokenUsage{}
					if haveUsage {
						cached := usage.PromptTokensDetails.CachedTokens
						u = TokenUsage{
							InputTokens:     usage.PromptTokens - cached,
							OutputTokens:    usage.CompletionTokens,
							CacheReadTokens: cached,
						}
					} else if o.options.local {
						// Not every local server reports usage; estimate so that
						// context management keeps working.
						u.InputTokens = estimateParamsTokens(params)
						u.OutputTokens = tokens.Estimate(content.String())
					}
					emit(ProviderEvent{
						Type: EventComplete,
						Response: &ProviderResponse{
							Content:      content.String(),
							ToolCalls:    toolCalls,
							Usage:        u,
							FinishReason: finishReason,
						},
					})
					return
				}
			}

			retry, after, final := o.handleError(ctx, attempts, err, emitted)
			if retry {
				if after > 0 {
					logging.WarnPersist(fmt.Sprintf("Retrying... attempt %d", attempts), logging.PersistTimeArg, after+100*time.Millisecond)
				}
				if !sleepCtx(ctx, after) {
					emit(ProviderEvent{Type: EventError, Error: ctx.Err()})
					return
				}
				continue
			}
			emit(ProviderEvent{Type: EventError, Error: final})
			return
		}
	}()

	return eventChan
}

func (o *openaiClient) toolCalls(completion openai.ChatCompletion) []message.ToolCall {
	var toolCalls []message.ToolCall

	if len(completion.Choices) > 0 && len(completion.Choices[0].Message.ToolCalls) > 0 {
		for _, call := range completion.Choices[0].Message.ToolCalls {
			toolCall := message.ToolCall{
				ID:       call.ID,
				Name:     call.Function.Name,
				Input:    call.Function.Arguments,
				Type:     "function",
				Finished: true,
			}
			toolCalls = append(toolCalls, toolCall)
		}
	}

	return toolCalls
}

func (o *openaiClient) usage(completion openai.ChatCompletion) TokenUsage {
	cachedTokens := completion.Usage.PromptTokensDetails.CachedTokens
	inputTokens := completion.Usage.PromptTokens - cachedTokens

	return TokenUsage{
		InputTokens:         inputTokens,
		OutputTokens:        completion.Usage.CompletionTokens,
		CacheCreationTokens: 0, // OpenAI doesn't provide this directly
		CacheReadTokens:     cachedTokens,
	}
}

func WithOpenAIBaseURL(baseURL string) OpenAIOption {
	return func(options *openaiOptions) {
		options.baseURL = baseURL
	}
}

func WithOpenAIExtraHeaders(headers map[string]string) OpenAIOption {
	return func(options *openaiOptions) {
		options.extraHeaders = headers
	}
}

func WithOpenAIDisableCache() OpenAIOption {
	return func(options *openaiOptions) {
		options.disableCache = true
	}
}

func WithReasoningEffort(effort string) OpenAIOption {
	return func(options *openaiOptions) {
		defaultReasoningEffort := "medium"
		switch effort {
		case "low", "medium", "high":
			defaultReasoningEffort = effort
		default:
			logging.Warn("Invalid reasoning effort, using default: medium")
		}
		options.reasoningEffort = defaultReasoningEffort
	}
}
