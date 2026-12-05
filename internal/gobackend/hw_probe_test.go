// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package gobackend

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestSelectDRAMWorkers(t *testing.T) {
	profile := &hwProbeProfile{
		MaxProbedWorkers: 16,
		BandwidthGBps: map[string]float64{
			"1":  52.0,
			"2":  58.0,
			"4":  60.4,
			"6":  59.8,
			"8":  59.1,
			"12": 58.9,
			"16": 59.5,
		},
		PeakBandwidthGBps: 60.4,
	}
	// 97% of 60.4 = 58.588 -> worker count 4 is the smallest >= 58.588.
	if got := selectDRAMWorkers(profile, 16); got != 4 {
		t.Fatalf("selectDRAMWorkers(max=16) = %d, want 4", got)
	}
	if got := selectDRAMWorkers(profile, 8); got != 4 {
		t.Fatalf("selectDRAMWorkers(max=8) = %d, want 4", got)
	}
	if got := selectDRAMWorkers(profile, 2); got != 2 {
		t.Fatalf("selectDRAMWorkers(max=2) = %d, want 2", got)
	}
	if got := selectDRAMWorkers(profile, 1); got != 1 {
		t.Fatalf("selectDRAMWorkers(max=1) = %d, want 1", got)
	}

	// Scaling curve that needs 12 workers (e.g. wide-bus server/Apple Max).
	wide := &hwProbeProfile{
		MaxProbedWorkers: 16,
		BandwidthGBps: map[string]float64{
			"1":  40.0,
			"2":  78.0,
			"4":  150.0,
			"6":  210.0,
			"8":  260.0,
			"12": 297.0,
			"16": 300.0,
		},
		PeakBandwidthGBps: 300.0,
	}
	// 98.5% of 300 = 295.5 -> picks 12.
	if got := selectDRAMWorkers(wide, 16); got != 12 {
		t.Fatalf("selectDRAMWorkers(wide, max=16) = %d, want 12", got)
	}

	// Single-core spike (e.g. CCD0 3D V-Cache boost) must not inflate peak above w>=4 candidates.
	singleSpike := &hwProbeProfile{
		MaxProbedWorkers: 16,
		BandwidthGBps: map[string]float64{
			"1":  62.2,
			"2":  59.6,
			"4":  58.7,
			"6":  58.2,
			"8":  58.6,
			"12": 58.6,
			"16": 59.2,
		},
		PeakBandwidthGBps: 62.2,
	}
	if got := selectDRAMWorkers(singleSpike, 16); got != 4 {
		t.Fatalf("selectDRAMWorkers(singleSpike, max=16) = %d, want 4", got)
	}
}

func TestHWProbeCacheRoundTripAndReadme(t *testing.T) {
	tmpDir := t.TempDir()
	cachePath := filepath.Join(tmpDir, "gomlx", "compute", "hw_probe_v1.json")

	cf := &hwProbeCacheFile{
		Readme:  hwProbeReadme,
		Version: hwProbeVersion,
		Profiles: map[string]*hwProbeProfile{
			"test-key": {
				CPUModel:           "Test CPU",
				GOOS:               "linux",
				GOARCH:             "amd64",
				LogicalCPUs:        16,
				PhysicalCores:      8,
				TotalLLCCacheBytes: 64 << 20,
				ProbeBufferBytes:   256 << 20,
				MaxProbedWorkers:   8,
				BandwidthGBps:      map[string]float64{"1": 40, "2": 55, "4": 60, "8": 59},
				PeakBandwidthGBps:  60,
			},
		},
	}
	if err := saveHWProbeCacheFile(cachePath, cf); err != nil {
		t.Fatalf("saveHWProbeCacheFile: %+v", err)
	}

	raw, err := os.ReadFile(cachePath)
	if err != nil {
		t.Fatalf("ReadFile: %+v", err)
	}
	var rawMap map[string]any
	if err := json.Unmarshal(raw, &rawMap); err != nil {
		t.Fatalf("Unmarshal raw JSON: %+v", err)
	}
	readme, ok := rawMap["_README"].(string)
	if !ok || readme == "" {
		t.Fatalf("expected non-empty _README key in %s, got %#v", cachePath, rawMap["_README"])
	}

	// Ensure modifying/ignoring _README still loads cleanly.
	loaded := loadHWProbeCacheFile(cachePath)
	if loaded == nil {
		t.Fatalf("loadHWProbeCacheFile returned nil")
	}
	p := loaded.Profiles["test-key"]
	if p == nil || p.PeakBandwidthGBps != 60 || selectDRAMWorkers(p, 8) != 4 {
		t.Fatalf("unexpected loaded profile: %+v", p)
	}
}

func TestBackendNoProbeAndDRAMWorkersConfig(t *testing.T) {
	// Redirect cache to a fresh temp path and clear the in-memory cache so we also verify
	// that no_probe and dram_workers never run or write the disk probe.
	origOverride := hwProbeCachePathOverride
	tmpPath := filepath.Join(t.TempDir(), "hw_probe_v1.json")
	hwProbeCachePathOverride = tmpPath
	origProfile := hwProbeCachedProfile.Swap(nil)
	t.Cleanup(func() {
		hwProbeCachePathOverride = origOverride
		hwProbeCachedProfile.Store(origProfile)
	})

	bNoProbeRaw, err := New("no_probe,parallelism=8")
	if err != nil {
		t.Fatalf("New(no_probe): %+v", err)
	}
	defer bNoProbeRaw.Finalize()
	bNoProbe := bNoProbeRaw.(*Backend)
	if !bNoProbe.NoProbe {
		t.Fatalf("expected NoProbe=true")
	}
	wantNoProbe := bNoProbe.Scheduler.EffectiveParallelism()
	if got := bNoProbe.DRAMWorkers(64 << 20); got != wantNoProbe {
		t.Fatalf("DRAMWorkers with no_probe = %d, want %d", got, wantNoProbe)
	}
	if _, err := os.Stat(tmpPath); !os.IsNotExist(err) {
		t.Fatalf("expected no_probe to avoid creating probe cache file %s", tmpPath)
	}

	bOverrideRaw, err := New("dram_workers=2,parallelism=8")
	if err != nil {
		t.Fatalf("New(dram_workers=2): %+v", err)
	}
	defer bOverrideRaw.Finalize()
	bOverride := bOverrideRaw.(*Backend)
	wantOverride := min(2, bOverride.Scheduler.EffectiveParallelism())
	if got := bOverride.DRAMWorkers(64 << 20); got != wantOverride {
		t.Fatalf("DRAMWorkers with dram_workers=2 = %d, want %d", got, wantOverride)
	}
	if got := bOverride.DRAMWorkers(1024); got != wantOverride {
		t.Fatalf("DRAMWorkers with explicit override on small op = %d, want %d", got, wantOverride)
	}
	if _, err := os.Stat(tmpPath); !os.IsNotExist(err) {
		t.Fatalf("expected dram_workers override to avoid creating probe cache file %s", tmpPath)
	}

	// Invalid values should fail.
	if _, err := New("no_probe=maybe"); err == nil {
		t.Fatalf("expected error for invalid no_probe value")
	}
	if _, err := New("dram_workers=-1"); err == nil {
		t.Fatalf("expected error for negative dram_workers")
	}
}

func TestMeasureDRAMReadBandwidthSmallBuffer(t *testing.T) {
	// Fast sanity check on a 2 MiB buffer (avoids 512 MiB allocation during unit tests).
	buf := make([]byte, 2<<20)
	res, peak := measureDRAMReadBandwidth(buf, []int{1, 2})
	if len(res) != 2 || peak <= 0 || res["1"] <= 0 || res["2"] <= 0 {
		t.Fatalf("unexpected probe measurements: res=%v peak=%v", res, peak)
	}
}

func TestHWProbeLive(t *testing.T) {
	if os.Getenv("GOMLX_TEST_LIVE_PROBE") == "" {
		t.Skip("set GOMLX_TEST_LIVE_PROBE=1 to run the full DRAM probe against real hardware")
	}
	// Reset in-memory cache and write to a temp cache file so the user's cache isn't dirtied.
	origPath := hwProbeCachePathOverride
	hwProbeCachePathOverride = filepath.Join(t.TempDir(), "hw_probe_v1.json")
	hwProbeCachedProfile.Store(nil)
	t.Cleanup(func() {
		hwProbeCachePathOverride = origPath
		hwProbeCachedProfile.Store(nil)
	})

	bRaw, err := New("")
	if err != nil {
		t.Fatalf("New: %+v", err)
	}
	defer bRaw.Finalize()
	b := bRaw.(*Backend)

	w := b.DRAMWorkers(64 << 20)
	raw, err := os.ReadFile(hwProbeCachePathOverride)
	if err != nil {
		t.Fatalf("ReadFile(%s): %+v", hwProbeCachePathOverride, err)
	}
	t.Logf("Backend: %s\nDRAMWorkers(64MiB) = %d\n%s", b.Description(), w, string(raw))

	// Verify second load hits disk cache when in-memory cache is cleared.
	hwProbeCachedProfile.Store(nil)
	w2 := b.DRAMWorkers(64 << 20)
	if w2 != w {
		t.Fatalf("cached DRAMWorkers = %d, want %d", w2, w)
	}
}
