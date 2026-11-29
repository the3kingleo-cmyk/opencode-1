package tools

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/opencode-ai/opencode/internal/history"
	"github.com/opencode-ai/opencode/internal/permission"
	"github.com/opencode-ai/opencode/internal/pubsub"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type allowAll struct {
	pubsub.Suscriber[permission.PermissionRequest]
	asked int
}

func (a *allowAll) GrantPersistant(permission.PermissionRequest) {}
func (a *allowAll) Grant(permission.PermissionRequest)           {}
func (a *allowAll) Deny(permission.PermissionRequest)            {}
func (a *allowAll) AutoApproveSession(string)                    {}
func (a *allowAll) Request(permission.CreatePermissionRequest) bool {
	a.asked++
	return true
}

type memHistory struct {
	history.Service
	files map[string]history.File
}

func (m *memHistory) Create(ctx context.Context, sid, path, content string) (history.File, error) {
	f := history.File{SessionID: sid, Path: path, Content: content}
	m.files[sid+path] = f
	return f, nil
}
func (m *memHistory) CreateVersion(ctx context.Context, sid, path, content string) (history.File, error) {
	return m.Create(ctx, sid, path, content)
}
func (m *memHistory) GetByPathAndSession(ctx context.Context, path, sid string) (history.File, error) {
	if f, ok := m.files[sid+path]; ok {
		return f, nil
	}
	return history.File{}, os.ErrNotExist
}

func call(t *testing.T, tool BaseTool, ctx context.Context, params any) ToolResponse {
	t.Helper()
	b, err := json.Marshal(params)
	require.NoError(t, err)
	resp, err := tool.Run(ctx, ToolCall{ID: "1", Name: tool.Info().Name, Input: string(b)})
	require.NoError(t, err)
	return resp
}

func write(t *testing.T, path, content string) {
	t.Helper()
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
	require.NoError(t, os.WriteFile(path, []byte(content), 0o644))
}

func sessionCtx() context.Context {
	ctx := context.WithValue(context.Background(), SessionIDContextKey, "s1")
	return context.WithValue(ctx, MessageIDContextKey, "m1")
}

func TestViewReadsLargeFileInSlices(t *testing.T) {
	dir := t.TempDir()
	var sb strings.Builder
	for i := 1; i <= 100000; i++ { // ~1.2 MB: used to be refused (limit was 250 KB)
		sb.WriteString("line number ")
		sb.WriteString(strings.Repeat("x", 3))
		sb.WriteString("\n")
	}
	p := filepath.Join(dir, "big.txt")
	write(t, p, sb.String())
	resp := call(t, NewViewTool(nil), context.Background(), ViewParams{FilePath: p, Offset: 99000, Limit: 5})
	assert.False(t, resp.IsError, resp.Content)
	assert.Contains(t, resp.Content, "99001")
	assert.Contains(t, resp.Content, "line number")
}

func TestViewLongLineAndOutputCap(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "min.js")
	write(t, p, strings.Repeat("a", 2_000_000)+"\nsecond\n") // a minified file: one huge line
	resp := call(t, NewViewTool(nil), context.Background(), ViewParams{FilePath: p})
	assert.False(t, resp.IsError, resp.Content)
	assert.Less(t, len(resp.Content), MaxViewOutputBytes+2000, "output is capped")
	assert.Contains(t, resp.Content, "second")
}

func TestViewRejectsBinaryButNotSVGOrDotfiles(t *testing.T) {
	dir := t.TempDir()
	write(t, filepath.Join(dir, "a.bin"), "\x00\x01\x02binary")
	assert.True(t, call(t, NewViewTool(nil), context.Background(), ViewParams{FilePath: filepath.Join(dir, "a.bin")}).IsError)
	write(t, filepath.Join(dir, "logo.svg"), "<svg></svg>")
	assert.False(t, call(t, NewViewTool(nil), context.Background(), ViewParams{FilePath: filepath.Join(dir, "logo.svg")}).IsError)
	write(t, filepath.Join(dir, ".env.example"), "A=1")
	assert.False(t, call(t, NewViewTool(nil), context.Background(), ViewParams{FilePath: filepath.Join(dir, ".env.example")}).IsError)
}

func TestViewRelativePathUsesWorkingDirectory(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)
	write(t, filepath.Join(dir, "sub", "f.txt"), "hello")
	resp := call(t, NewViewTool(nil), context.Background(), ViewParams{FilePath: "sub/f.txt"})
	assert.False(t, resp.IsError, resp.Content)
	assert.Contains(t, resp.Content, "hello")
}

func TestGlobFindsDotfilesAndSkipsGit(t *testing.T) {
	root := t.TempDir()
	proj := filepath.Join(root, ".hiddenparent", "proj") // project below a dot-directory: used to match nothing
	write(t, filepath.Join(proj, ".github", "workflows", "ci.yml"), "x")
	write(t, filepath.Join(proj, "src", "main.go"), "package main")
	write(t, filepath.Join(proj, ".gitignore"), "ignored.go\n")
	write(t, filepath.Join(proj, "ignored.go"), "package x")
	write(t, filepath.Join(proj, ".git", "config"), "x")
	write(t, filepath.Join(proj, "node_modules", "dep", "index.js"), "x")

	g := NewGlobTool()
	resp := call(t, g, context.Background(), GlobParams{Pattern: "**/*", Path: proj})
	assert.Contains(t, resp.Content, "main.go")
	assert.Contains(t, resp.Content, "ci.yml", "hidden project files are visible")
	assert.Contains(t, resp.Content, ".gitignore")
	assert.NotContains(t, resp.Content, filepath.Join(".git", "config"))
	assert.NotContains(t, resp.Content, "node_modules")

	resp = call(t, g, context.Background(), GlobParams{Pattern: "*.go", Path: "src"})
	_ = resp // relative path resolves against the working directory (which has no src): must be a clean error, not a crash

	t.Chdir(proj)
	resp = call(t, g, context.Background(), GlobParams{Pattern: "*.go", Path: "src"})
	assert.Contains(t, resp.Content, "main.go")
}

func TestGrepDotfilesLeadingDashAndRelativePath(t *testing.T) {
	root := t.TempDir()
	proj := filepath.Join(root, ".work", "proj")
	write(t, filepath.Join(proj, ".github", "ci.yml"), "needle in yaml\n")
	write(t, filepath.Join(proj, "a.go"), "// -v flag\nneedle here\n")
	write(t, filepath.Join(proj, ".git", "x"), "needle in git\n")
	write(t, filepath.Join(proj, "long.txt"), "needle"+strings.Repeat("y", 100000)+"\n")

	g := NewGrepTool()
	resp := call(t, g, context.Background(), GrepParams{Pattern: "needle", Path: proj})
	assert.Contains(t, resp.Content, "ci.yml")
	assert.Contains(t, resp.Content, "a.go")
	assert.NotContains(t, resp.Content, filepath.Join(".git", "x"))
	assert.Less(t, len(resp.Content), 20000, "very long matching lines are shortened")

	resp = call(t, g, context.Background(), GrepParams{Pattern: "-v flag", Path: proj})
	assert.Contains(t, resp.Content, "a.go", "pattern starting with a dash is a pattern, not an rg option")

	t.Chdir(proj)
	resp = call(t, g, context.Background(), GrepParams{Pattern: "needle", Path: ".github"})
	assert.Contains(t, resp.Content, "ci.yml")
}

func TestEditCreateDeleteReplaceReportSuccess(t *testing.T) {
	dir := t.TempDir()
	perms := &allowAll{}
	e := NewEditTool(nil, perms, &memHistory{files: map[string]history.File{}})
	ctx := sessionCtx()
	p := filepath.Join(dir, "new", "f.txt")

	// create (used to run on into the "replace" branch and report an error)
	resp := call(t, e, ctx, EditParams{FilePath: p, NewString: "hello world\nsecond\n"})
	assert.False(t, resp.IsError, resp.Content)
	b, err := os.ReadFile(p)
	require.NoError(t, err)
	assert.Equal(t, "hello world\nsecond\n", string(b))

	// replace
	resp = call(t, e, ctx, EditParams{FilePath: p, OldString: "hello", NewString: "goodbye"})
	assert.False(t, resp.IsError, resp.Content)
	b, _ = os.ReadFile(p)
	assert.Equal(t, "goodbye world\nsecond\n", string(b))

	// delete
	resp = call(t, e, ctx, EditParams{FilePath: p, OldString: "second\n"})
	assert.False(t, resp.IsError, resp.Content)
	b, _ = os.ReadFile(p)
	assert.Equal(t, "goodbye world\n", string(b))

	// creating over an existing file is a clear error
	resp = call(t, e, ctx, EditParams{FilePath: p, NewString: "x"})
	assert.True(t, resp.IsError)
	assert.Contains(t, resp.Content, "already exists")
	assert.Greater(t, perms.asked, 0)
}

func TestListDirectoryIsBreadthFirstAndComplete(t *testing.T) {
	dir := t.TempDir()
	for i := 0; i < 30; i++ { // a deep tree must not hide top-level siblings
		write(t, filepath.Join(dir, "a", "b", "c", "d", "e", strings.Repeat("z", i+1)+".txt"), "x")
	}
	write(t, filepath.Join(dir, "z_top.txt"), "x")
	write(t, filepath.Join(dir, ".dotfile"), "x")
	write(t, filepath.Join(dir, "build", "out.txt"), "x")
	files, _, _ := listDirectory(dir, nil, 20)
	joined := strings.Join(files, "\n")
	assert.Contains(t, joined, "z_top.txt")
	assert.Contains(t, joined, ".dotfile")
	assert.Contains(t, joined, "build")
}
