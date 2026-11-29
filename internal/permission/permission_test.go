package permission

import (
	"sync"
	"testing"
	"time"

	"github.com/opencode-ai/opencode/internal/config"
	"github.com/stretchr/testify/assert"
)

func TestAutoApproveSessionAndDeny(t *testing.T) {
	s := NewPermissionService()
	s.AutoApproveSession("auto")
	assert.True(t, s.Request(CreatePermissionRequest{SessionID: "auto", ToolName: "bash", Action: "execute", Path: "/tmp"}))

	// A normal request waits for an answer.
	events := s.Subscribe(t.Context())
	done := make(chan bool, 1)
	go func() {
		done <- s.Request(CreatePermissionRequest{SessionID: "other", ToolName: "bash", Action: "execute", Path: "/tmp"})
	}()
	select {
	case ev := <-events:
		s.Deny(ev.Payload)
	case <-time.After(5 * time.Second):
		t.Fatal("no permission request was published")
	}
	select {
	case ok := <-done:
		assert.False(t, ok)
	case <-time.After(5 * time.Second):
		t.Fatal("request did not return after Deny")
	}
}

func TestConcurrentRequestsAreRaceFree(t *testing.T) {
	s := NewPermissionService()
	var wg sync.WaitGroup
	for i := 0; i < 20; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			s.AutoApproveSession("x")
			s.Request(CreatePermissionRequest{SessionID: "x", ToolName: "t", Action: "a", Path: "/tmp"})
		}()
	}
	wg.Wait()
}

func TestGlobalAutoApproveFlag(t *testing.T) {
	// With no config loaded the flag is simply off.
	assert.False(t, config.AutoApprove())
}
