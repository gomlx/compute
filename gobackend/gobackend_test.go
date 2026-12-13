package gobackend

import (
	"flag"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"runtime"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/internal/must"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support/backendtest"
	"k8s.io/klog/v2"
)

var (
	backend compute.Backend

	configFlag = flag.String("config", "", "Go backend config string")
)

// TestCompliance runs all compute.Backend compliance tests.
func TestCompliance(t *testing.T) {
	backendtest.RunAll(t, backend, nil)
}

// TestFinalize runs the compute.Backend finalization and concurrency compliance tests.
func TestFinalize(t *testing.T) {
	backendtest.TestFinalize(t, func() (compute.Backend, error) {
		return New(*configFlag)
	})
}

func init() {
	klog.InitFlags(nil)
}

func setup() {
	fmt.Printf("Available backends: %q\n", compute.List())
	// Perform your setup logic here
	if os.Getenv(compute.ConfigEnvVar) == "" {
		must.M(os.Setenv(compute.ConfigEnvVar, "go"))
	} else {
		fmt.Printf("\t$%s=%q\n", compute.ConfigEnvVar, os.Getenv(compute.ConfigEnvVar))
	}
	var err error
	if *configFlag != "" {
		backend, err = New(*configFlag)
	} else {
		backend, err = compute.New()
	}
	if err != nil {
		klog.Fatalf("Failed to create backend: %+v", err)
	}
	fmt.Printf("Backend: %s, %s\n", backend.Name(), backend.Description())
}

func teardown() {
	backend.Finalize()
}

func TestMain(m *testing.M) {
	flag.Parse()
	setup()
	code := m.Run() // Run all tests in the file
	teardown()
	os.Exit(code)
}

// BenchmarkCompliance runs all compliance (backendtest) compute.Backend benchmarks on the given backend.
// To run:
//
//	$ go test -bench=. -benchmem
func BenchmarkCompliance(b *testing.B) {
	fmt.Printf("Running benchmarks on backend: %s, %s\n", backend.Name(), backend.Description())
	backendtest.RunAllBenchmarks(b, backend)
}

// TestParallelConvBranches verifies that multiple parallel ConvGeneral branches
// (exercising inter-op + intra-op SME/SIMD scheduling) produce accurate results
// across repeated executions and never return unwritten pooled buffers (issue #108).
func TestParallelConvBranches(t *testing.T) {
	rng := rand.New(rand.NewPCG(42, 1))
	axes := compute.ConvolveAxesConfig{
		InputBatch:           0,
		InputSpatial:         []int{1, 2},
		InputChannels:        3,
		KernelSpatial:        []int{0, 1},
		KernelInputChannels:  2,
		KernelOutputChannels: 3,
		OutputBatch:          0,
		OutputSpatial:        []int{1, 2},
		OutputChannels:       3,
	}

	for _, tc := range []struct {
		name  string
		inC   int
		outC  int
		kSize int
		pad   [][2]int
	}{
		{"4x_3x3", 32, 64, 3, [][2]int{{1, 1}, {1, 1}}},
		{"4x_1x1", 64, 64, 1, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			inShape := shapes.Make(dtypes.Float32, 1, 64, 128, tc.inC)
			builder := backend.Builder("parallel_conv_" + tc.name)
			fn := builder.Main()
			x, err := fn.Parameter("x", inShape, nil)
			if err != nil {
				t.Fatal(err)
			}
			var sum compute.Value
			for range 4 {
				kData := make([]float32, tc.kSize*tc.kSize*tc.inC*tc.outC)
				for i := range kData {
					kData[i] = (rng.Float32() - 0.5) * 0.2
				}
				kNode, err := fn.Constant(kData, tc.kSize, tc.kSize, tc.inC, tc.outC)
				if err != nil {
					t.Fatal(err)
				}
				c, err := fn.ConvGeneral(x, kNode, axes, []int{1, 1}, tc.pad, nil, nil, 1, 1)
				if err != nil {
					t.Fatal(err)
				}
				if sum == nil {
					sum = c
				} else {
					sum, err = fn.Add(sum, c)
					if err != nil {
						t.Fatal(err)
					}
				}
			}
			if err := fn.Return([]compute.Value{sum}, nil); err != nil {
				t.Fatal(err)
			}
			exec, err := builder.Compile()
			if err != nil {
				t.Fatal(err)
			}
			defer exec.Finalize()

			inData := make([]float32, inShape.Size())
			for i := range inData {
				inData[i] = rng.Float32() - 0.5
			}
			inBuf, err := backend.BufferFromFlatData(0, inData, inShape)
			if err != nil {
				t.Fatal(err)
			}
			defer inBuf.Finalize()

			prevProcs := runtime.GOMAXPROCS(1)
			refOuts, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
			runtime.GOMAXPROCS(prevProcs)
			if err != nil {
				t.Fatal(err)
			}
			refShape, err := refOuts[0].Shape()
			if err != nil {
				t.Fatal(err)
			}
			ref := make([]float32, refShape.Size())
			if err := refOuts[0].ToFlatData(ref); err != nil {
				t.Fatal(err)
			}
			_ = refOuts[0].Finalize()

			for round := range 10 {
				outs, err := exec.Execute([]compute.Buffer{inBuf}, []bool{false}, 0)
				if err != nil {
					t.Fatalf("round %d Execute failed: %+v", round, err)
				}
				got := make([]float32, len(ref))
				if err := outs[0].ToFlatData(got); err != nil {
					t.Fatal(err)
				}
				_ = outs[0].Finalize()
				for i := range got {
					if diff := math.Abs(float64(got[i] - ref[i])); diff > 1e-4 {
						t.Fatalf("round %d idx %d: got %v, want %v (diff %v)", round, i, got[i], ref[i], diff)
					}
				}
			}
		})
	}
}
