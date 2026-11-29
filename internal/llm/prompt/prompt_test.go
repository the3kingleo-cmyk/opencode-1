package prompt

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/opencode-ai/opencode/internal/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGetContextFromPaths(t *testing.T) {
	t.Parallel()

	tmpDir := t.TempDir()
	_, err := config.Load(tmpDir, false)
	if err != nil {
		t.Fatalf("Failed to load config: %v", err)
	}
	cfg := config.Get()
	cfg.WorkingDir = tmpDir
	cfg.ContextPaths = []string{
		"file.txt",
		"directory/",
	}
	testFiles := []string{
		"file.txt",
		"directory/file_a.txt",
		"directory/file_b.txt",
		"directory/file_c.txt",
	}

	createTestFiles(t, tmpDir, testFiles)

	context := getContextFromPaths()
	expectedContext := fmt.Sprintf("# From:%s/file.txt\nfile.txt: test content\n# From:%s/directory/file_a.txt\ndirectory/file_a.txt: test content\n# From:%s/directory/file_b.txt\ndirectory/file_b.txt: test content\n# From:%s/directory/file_c.txt\ndirectory/file_c.txt: test content", tmpDir, tmpDir, tmpDir, tmpDir)
	assert.Equal(t, expectedContext, context)
}

func createTestFiles(t *testing.T, tmpDir string, testFiles []string) {
	t.Helper()
	for _, path := range testFiles {
		fullPath := filepath.Join(tmpDir, path)
		if path[len(path)-1] == '/' {
			err := os.MkdirAll(fullPath, 0755)
			require.NoError(t, err)
		} else {
			dir := filepath.Dir(fullPath)
			err := os.MkdirAll(dir, 0755)
			require.NoError(t, err)
			err = os.WriteFile(fullPath, []byte(path+": test content"), 0644)
			require.NoError(t, err)
		}
	}
}

func TestProjectMemoryOrderIsStableAndKeepsAppendedNotes(t *testing.T) {
	dir := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(dir, "OpenCode.md"), []byte("memory"), 0o644))
	require.NoError(t, os.WriteFile(filepath.Join(dir, "AGENTS.md"), []byte("agents"), 0o644))
	paths := []string{"CLAUDE.md", "OpenCode.md", "AGENTS.md"}
	want := processContextPaths(dir, paths)
	for i := 0; i < 20; i++ {
		assert.Equal(t, want, processContextPaths(dir, paths))
	}
	assert.Contains(t, want, "memory")
	assert.Less(t, indexOf(want, "memory"), indexOf(want, "agents"))

	// A long memory file: the first instructions and the newest appended learning both survive.
	long := "FIRST-RULE\n" + string(make([]byte, 0))
	for i := 0; i < 5000; i++ {
		long += "filler line\n"
	}
	long += "NEWEST-LEARNING\n"
	out := capProjectContext(long, "local")
	assert.Contains(t, out, "FIRST-RULE")
	assert.Contains(t, out, "NEWEST-LEARNING")
	assert.Less(t, len(out), 7000)
}

func indexOf(s, sub string) int {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return i
		}
	}
	return -1
}

func TestMissingLowercaseNameDoesNotHideOpenCodeMd(t *testing.T) {
	dir := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(dir, "OpenCode.md"), []byte("the-memory"), 0o644))
	// "opencode.md" is listed first in the defaults but does not exist.
	out := processContextPaths(dir, []string{"opencode.md", "OpenCode.md", "OPENCODE.md"})
	assert.Contains(t, out, "the-memory")
	assert.Equal(t, 1, strings.Count(out, "the-memory"))
}
