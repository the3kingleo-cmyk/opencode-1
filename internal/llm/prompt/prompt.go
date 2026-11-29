package prompt

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"

	"github.com/opencode-ai/opencode/internal/config"
	"github.com/opencode-ai/opencode/internal/llm/models"
	"github.com/opencode-ai/opencode/internal/logging"
)

func GetAgentPrompt(agentName config.AgentName, provider models.ModelProvider) string {
	basePrompt := ""
	switch agentName {
	case config.AgentCoder:
		basePrompt = CoderPrompt(provider)
	case config.AgentTitle:
		basePrompt = TitlePrompt(provider)
	case config.AgentTask:
		basePrompt = TaskPrompt(provider)
	case config.AgentSummarizer:
		basePrompt = SummarizerPrompt(provider)
	default:
		basePrompt = "You are a helpful assistant"
	}

	if agentName == config.AgentCoder || agentName == config.AgentTask {
		// Add context from project-specific instruction files if they exist
		contextContent := getContextFromPaths()
		logging.Debug("Context content", "Context", contextContent)
		contextContent = capProjectContext(contextContent, provider)
		if contextContent != "" {
			return fmt.Sprintf("%s\n\n# Project-Specific Context\n Make sure to follow the instructions in the context below\n%s", basePrompt, contextContent)
		}
	}
	return basePrompt
}

// Project instruction files are pasted into every request, so they must not
// be allowed to eat the whole context window.
const (
	maxProjectContextChars      = 60000
	maxLocalProjectContextChars = 6000
)

func capProjectContext(content string, provider models.ModelProvider) string {
	limit := maxProjectContextChars
	if provider == models.ProviderLocal {
		limit = maxLocalProjectContextChars
		// Allow more for big windows: about 1/8 of the window at 3 bytes/token.
		if cfg := config.Get(); cfg != nil {
			if w := localContextWindow(cfg); w > 0 {
				limit = max(limit, min(int(w)*3/8, 30000))
			}
		}
	}
	if len(content) <= limit {
		return content
	}
	// Keep the start (the main instructions) and the end: learnings are
	// appended to the end of the memory file, so the newest notes live there.
	head, tail := limit/3, limit-limit/3
	h := content[:head]
	for len(h) > 0 && !utf8.ValidString(h) {
		h = h[:len(h)-1]
	}
	t := content[len(content)-tail:]
	for len(t) > 0 && !utf8.ValidString(t) {
		t = t[1:]
	}
	return h + "\n\n[... middle of the project instructions cut to fit the context window ...]\n\n" + t
}

func localContextWindow(cfg *config.Config) int64 {
	if ac, ok := cfg.Agents[config.AgentCoder]; ok {
		if m, ok := models.SupportedModels[ac.Model]; ok {
			return models.EffectiveContextWindow(m)
		}
	}
	return 0
}

// getContextFromPaths reads the project memory/instruction files (OpenCode.md,
// CLAUDE.md, AGENTS.md, ...). It is read each time an agent is created.
func getContextFromPaths() string {
	cfg := config.Get()
	return processContextPaths(cfg.WorkingDir, cfg.ContextPaths)
}

func processContextPaths(workDir string, paths []string) string {
	// Skip files already added. Compared by identity (os.SameFile), not by
	// lower-cased name: on Linux "opencode.md" and "OpenCode.md" are different
	// files, and a missing "opencode.md" must not hide an existing "OpenCode.md"
	// (it used to, so the project memory was often silently not loaded).
	var seen []os.FileInfo
	var results []string
	add := func(path string) {
		info, err := os.Stat(path)
		if err != nil || info.IsDir() {
			return
		}
		for _, o := range seen {
			if os.SameFile(o, info) {
				return
			}
		}
		if result := processFile(path); result != "" {
			seen = append(seen, info)
			results = append(results, result)
		}
	}

	// Sequential on purpose: the order of the configured paths is the order
	// in the prompt, so results do not change from run to run.
	for _, p := range paths {
		if strings.HasSuffix(p, "/") {
			filepath.WalkDir(filepath.Join(workDir, p), func(path string, d os.DirEntry, err error) error {
				if err != nil {
					return nil
				}
				if !d.IsDir() {
					add(path)
				}
				return nil
			})
		} else {
			add(filepath.Join(workDir, p))
		}
	}
	return strings.Join(results, "\n")
}

func processFile(filePath string) string {
	content, err := os.ReadFile(filePath)
	if err != nil {
		return ""
	}
	return "# From:" + filePath + "\n" + string(content)
}
