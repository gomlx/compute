// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package profile

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"io"
	"math"

	"github.com/pkg/errors"
)

// Minimal, zero-dependency pure-Go encoder and decoder for Google's pprof wire format
// (perftools.profiles.Profile, profile.proto).
//
// Reference schema: https://github.com/google/pprof/blob/main/proto/profile.proto

type pprofProfile struct {
	SampleType        []*pprofValueType
	Sample            []*pprofSample
	Mapping           []*pprofMapping
	Location          []*pprofLocation
	Function          []*pprofFunction
	StringTable       []string
	DropFrames        int64
	KeepFrames        int64
	TimeNanos         int64
	DurationNanos     int64
	PeriodType        *pprofValueType
	Period            int64
	Comment           []int64
	DefaultSampleType int64

	strIdx map[string]int64
}

type pprofValueType struct {
	Type int64 // string table index
	Unit int64 // string table index
}

type pprofSample struct {
	LocationID []uint64
	Value      []int64
	Label      []*pprofLabel
}

type pprofLabel struct {
	Key     int64 // string table index
	Str     int64 // string table index
	Num     int64
	NumUnit int64 // string table index
}

type pprofMapping struct {
	ID              uint64
	MemoryStart     uint64
	MemoryLimit     uint64
	FileOffset      uint64
	Filename        int64
	BuildID         int64
	HasFunctions    bool
	HasFilenames    bool
	HasLineNumbers  bool
	HasInlineFrames bool
}

type pprofLocation struct {
	ID        uint64
	MappingID uint64
	Address   uint64
	Line      []pprofLine
	IsFolded  bool
}

type pprofLine struct {
	FunctionID uint64
	Line       int64
	Column     int64
}

type pprofFunction struct {
	ID         uint64
	Name       int64
	SystemName int64
	Filename   int64
	StartLine  int64
}

func newPProfProfile() *pprofProfile {
	return &pprofProfile{
		StringTable: []string{""}, // index 0 must always be ""
		strIdx:      map[string]int64{"": 0},
	}
}

func (p *pprofProfile) internString(s string) int64 {
	if p.strIdx == nil {
		p.strIdx = make(map[string]int64, len(p.StringTable)+16)
		for i, existing := range p.StringTable {
			p.strIdx[existing] = int64(i)
		}
		if len(p.StringTable) == 0 {
			p.StringTable = append(p.StringTable, "")
			p.strIdx[""] = 0
		}
	}
	if idx, ok := p.strIdx[s]; ok {
		return idx
	}
	idx := int64(len(p.StringTable))
	p.StringTable = append(p.StringTable, s)
	p.strIdx[s] = idx
	return idx
}

func (p *pprofProfile) str(idx int64) string {
	if idx < 0 || int(idx) >= len(p.StringTable) {
		return ""
	}
	return p.StringTable[idx]
}

// --- Low-level protobuf wire encoding ---

type protoWriter struct {
	buf []byte
}

func (w *protoWriter) appendVarint(v uint64) {
	w.buf = binary.AppendUvarint(w.buf, v)
}

func (w *protoWriter) appendTag(fieldNum int, wireType int) {
	w.appendVarint(uint64(fieldNum<<3 | wireType))
}

func (w *protoWriter) writeInt64(fieldNum int, v int64) {
	if v == 0 {
		return
	}
	w.appendTag(fieldNum, 0)
	w.appendVarint(uint64(v))
}

func (w *protoWriter) writeUint64(fieldNum int, v uint64) {
	if v == 0 {
		return
	}
	w.appendTag(fieldNum, 0)
	w.appendVarint(v)
}

func (w *protoWriter) writeBool(fieldNum int, v bool) {
	if !v {
		return
	}
	w.appendTag(fieldNum, 0)
	w.appendVarint(1)
}

func (w *protoWriter) writeString(fieldNum int, s string) {
	// Always write string table entries (even empty string at index 0!).
	w.appendTag(fieldNum, 2)
	w.appendVarint(uint64(len(s)))
	w.buf = append(w.buf, s...)
}

func (w *protoWriter) writeBytes(fieldNum int, data []byte) {
	if len(data) == 0 {
		return
	}
	w.appendTag(fieldNum, 2)
	w.appendVarint(uint64(len(data)))
	w.buf = append(w.buf, data...)
}

func (w *protoWriter) writePackedUint64(fieldNum int, vals []uint64) {
	if len(vals) == 0 {
		return
	}
	var sub protoWriter
	for _, v := range vals {
		sub.appendVarint(v)
	}
	w.writeBytes(fieldNum, sub.buf)
}

func (w *protoWriter) writePackedInt64(fieldNum int, vals []int64) {
	if len(vals) == 0 {
		return
	}
	var sub protoWriter
	for _, v := range vals {
		sub.appendVarint(uint64(v))
	}
	w.writeBytes(fieldNum, sub.buf)
}

func (vt *pprofValueType) marshal() []byte {
	var w protoWriter
	w.writeInt64(1, vt.Type)
	w.writeInt64(2, vt.Unit)
	return w.buf
}

func (l *pprofLabel) marshal() []byte {
	var w protoWriter
	w.writeInt64(1, l.Key)
	w.writeInt64(2, l.Str)
	w.writeInt64(3, l.Num)
	w.writeInt64(4, l.NumUnit)
	return w.buf
}

func (s *pprofSample) marshal() []byte {
	var w protoWriter
	w.writePackedUint64(1, s.LocationID)
	w.writePackedInt64(2, s.Value)
	for _, lbl := range s.Label {
		w.writeBytes(3, lbl.marshal())
	}
	return w.buf
}

func (m *pprofMapping) marshal() []byte {
	var w protoWriter
	w.writeUint64(1, m.ID)
	w.writeUint64(2, m.MemoryStart)
	w.writeUint64(3, m.MemoryLimit)
	w.writeUint64(4, m.FileOffset)
	w.writeInt64(5, m.Filename)
	w.writeInt64(6, m.BuildID)
	w.writeBool(7, m.HasFunctions)
	w.writeBool(8, m.HasFilenames)
	w.writeBool(9, m.HasLineNumbers)
	w.writeBool(10, m.HasInlineFrames)
	return w.buf
}

func (ln pprofLine) marshal() []byte {
	var w protoWriter
	w.writeUint64(1, ln.FunctionID)
	w.writeInt64(2, ln.Line)
	w.writeInt64(3, ln.Column)
	return w.buf
}

func (loc *pprofLocation) marshal() []byte {
	var w protoWriter
	w.writeUint64(1, loc.ID)
	w.writeUint64(2, loc.MappingID)
	w.writeUint64(3, loc.Address)
	for _, ln := range loc.Line {
		w.writeBytes(4, ln.marshal())
	}
	w.writeBool(5, loc.IsFolded)
	return w.buf
}

func (fn *pprofFunction) marshal() []byte {
	var w protoWriter
	w.writeUint64(1, fn.ID)
	w.writeInt64(2, fn.Name)
	w.writeInt64(3, fn.SystemName)
	w.writeInt64(4, fn.Filename)
	w.writeInt64(5, fn.StartLine)
	return w.buf
}

func (p *pprofProfile) marshal() []byte {
	var w protoWriter
	for _, st := range p.SampleType {
		w.writeBytes(1, st.marshal())
	}
	for _, s := range p.Sample {
		w.writeBytes(2, s.marshal())
	}
	for _, m := range p.Mapping {
		w.writeBytes(3, m.marshal())
	}
	for _, loc := range p.Location {
		w.writeBytes(4, loc.marshal())
	}
	for _, fn := range p.Function {
		w.writeBytes(5, fn.marshal())
	}
	for _, str := range p.StringTable {
		w.writeString(6, str)
	}
	w.writeInt64(7, p.DropFrames)
	w.writeInt64(8, p.KeepFrames)
	w.writeInt64(9, p.TimeNanos)
	w.writeInt64(10, p.DurationNanos)
	if p.PeriodType != nil {
		w.writeBytes(11, p.PeriodType.marshal())
	}
	w.writeInt64(12, p.Period)
	w.writePackedInt64(13, p.Comment)
	w.writeInt64(14, p.DefaultSampleType)
	return w.buf
}

func (p *pprofProfile) writeGzip(dst io.Writer) error {
	gz := gzip.NewWriter(dst)
	if _, err := gz.Write(p.marshal()); err != nil {
		_ = gz.Close()
		return errors.Wrap(err, "failed to write gzipped pprof profile")
	}
	if err := gz.Close(); err != nil {
		return errors.Wrap(err, "failed to close gzipped pprof profile")
	}
	return nil
}

// --- Low-level protobuf wire decoding ---

type protoReader struct {
	data []byte
	pos  int
}

func (r *protoReader) eof() bool {
	return r.pos >= len(r.data)
}

func (r *protoReader) readVarint() (uint64, error) {
	v, n := binary.Uvarint(r.data[r.pos:])
	if n <= 0 {
		return 0, errors.Errorf("invalid protobuf varint at offset %d", r.pos)
	}
	r.pos += n
	return v, nil
}

func (r *protoReader) readBytes() ([]byte, error) {
	length, err := r.readVarint()
	if err != nil {
		return nil, err
	}
	if length > uint64(len(r.data)-r.pos) {
		return nil, errors.Errorf("truncated protobuf bytes field (len=%d, rem=%d)", length, len(r.data)-r.pos)
	}
	b := r.data[r.pos : r.pos+int(length)]
	r.pos += int(length)
	return b, nil
}

func (r *protoReader) skipField(wireType int) error {
	switch wireType {
	case 0: // varint
		_, err := r.readVarint()
		return err
	case 1: // 64-bit
		if r.pos+8 > len(r.data) {
			return errors.New("truncated 64-bit protobuf field")
		}
		r.pos += 8
		return nil
	case 2: // length-delimited
		_, err := r.readBytes()
		return err
	case 5: // 32-bit
		if r.pos+4 > len(r.data) {
			return errors.New("truncated 32-bit protobuf field")
		}
		r.pos += 4
		return nil
	default:
		return errors.Errorf("unsupported protobuf wire type %d", wireType)
	}
}

func decodePProfGzip(raw []byte) (*pprofProfile, error) {
	var data []byte
	if len(raw) >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
		gz, err := gzip.NewReader(bytes.NewReader(raw))
		if err != nil {
			return nil, errors.Wrap(err, "failed to open gzipped pprof")
		}
		defer gz.Close()
		data, err = io.ReadAll(gz)
		if err != nil {
			return nil, errors.Wrap(err, "failed to decompress pprof")
		}
	} else {
		data = raw
	}
	return unmarshalPProfProfile(data)
}

func unmarshalPProfProfile(data []byte) (*pprofProfile, error) {
	p := &pprofProfile{}
	r := protoReader{data: data}
	for !r.eof() {
		tag, err := r.readVarint()
		if err != nil {
			return nil, err
		}
		fieldNum := int(tag >> 3)
		wireType := int(tag & 0x7)
		switch fieldNum {
		case 1:
			b, err := r.readBytes()
			if err != nil {
				return nil, err
			}
			vt, err := unmarshalValueType(b)
			if err != nil {
				return nil, err
			}
			p.SampleType = append(p.SampleType, vt)
		case 2:
			b, err := r.readBytes()
			if err != nil {
				return nil, err
			}
			s, err := unmarshalSample(b)
			if err != nil {
				return nil, err
			}
			p.Sample = append(p.Sample, s)
		case 3:
			b, err := r.readBytes()
			if err != nil {
				return nil, err
			}
			m, err := unmarshalMapping(b)
			if err != nil {
				return nil, err
			}
			p.Mapping = append(p.Mapping, m)
		case 4:
			b, err := r.readBytes()
			if err != nil {
				return nil, err
			}
			loc, err := unmarshalLocation(b)
			if err != nil {
				return nil, err
			}
			p.Location = append(p.Location, loc)
		case 5:
			b, err := r.readBytes()
			if err != nil {
				return nil, err
			}
			fn, err := unmarshalFunction(b)
			if err != nil {
				return nil, err
			}
			p.Function = append(p.Function, fn)
		case 6:
			b, err := r.readBytes()
			if err != nil {
				return nil, err
			}
			p.StringTable = append(p.StringTable, string(b))
		case 7:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			p.DropFrames = int64(v)
		case 8:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			p.KeepFrames = int64(v)
		case 9:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			p.TimeNanos = int64(v)
		case 10:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			p.DurationNanos = int64(v)
		case 11:
			b, err := r.readBytes()
			if err != nil {
				return nil, err
			}
			vt, err := unmarshalValueType(b)
			if err != nil {
				return nil, err
			}
			p.PeriodType = vt
		case 12:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			p.Period = int64(v)
		case 13:
			if wireType == 2 {
				b, err := r.readBytes()
				if err != nil {
					return nil, err
				}
				sub := protoReader{data: b}
				for !sub.eof() {
					v, err := sub.readVarint()
					if err != nil {
						return nil, err
					}
					p.Comment = append(p.Comment, int64(v))
				}
			} else {
				v, err := r.readVarint()
				if err != nil {
					return nil, err
				}
				p.Comment = append(p.Comment, int64(v))
			}
		case 14:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			p.DefaultSampleType = int64(v)
		default:
			if err := r.skipField(wireType); err != nil {
				return nil, err
			}
		}
	}
	return p, nil
}

func unmarshalValueType(data []byte) (*pprofValueType, error) {
	vt := &pprofValueType{}
	r := protoReader{data: data}
	for !r.eof() {
		tag, err := r.readVarint()
		if err != nil {
			return nil, err
		}
		fieldNum := int(tag >> 3)
		wireType := int(tag & 0x7)
		switch fieldNum {
		case 1:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			vt.Type = int64(v)
		case 2:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			vt.Unit = int64(v)
		default:
			if err := r.skipField(wireType); err != nil {
				return nil, err
			}
		}
	}
	return vt, nil
}

func unmarshalLabel(data []byte) (*pprofLabel, error) {
	l := &pprofLabel{}
	r := protoReader{data: data}
	for !r.eof() {
		tag, err := r.readVarint()
		if err != nil {
			return nil, err
		}
		fieldNum := int(tag >> 3)
		wireType := int(tag & 0x7)
		switch fieldNum {
		case 1:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			l.Key = int64(v)
		case 2:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			l.Str = int64(v)
		case 3:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			l.Num = int64(v)
		case 4:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			l.NumUnit = int64(v)
		default:
			if err := r.skipField(wireType); err != nil {
				return nil, err
			}
		}
	}
	return l, nil
}

func unmarshalSample(data []byte) (*pprofSample, error) {
	s := &pprofSample{}
	r := protoReader{data: data}
	for !r.eof() {
		tag, err := r.readVarint()
		if err != nil {
			return nil, err
		}
		fieldNum := int(tag >> 3)
		wireType := int(tag & 0x7)
		switch fieldNum {
		case 1:
			if wireType == 2 {
				b, err := r.readBytes()
				if err != nil {
					return nil, err
				}
				sub := protoReader{data: b}
				for !sub.eof() {
					v, err := sub.readVarint()
					if err != nil {
						return nil, err
					}
					s.LocationID = append(s.LocationID, v)
				}
			} else {
				v, err := r.readVarint()
				if err != nil {
					return nil, err
				}
				s.LocationID = append(s.LocationID, v)
			}
		case 2:
			if wireType == 2 {
				b, err := r.readBytes()
				if err != nil {
					return nil, err
				}
				sub := protoReader{data: b}
				for !sub.eof() {
					v, err := sub.readVarint()
					if err != nil {
						return nil, err
					}
					s.Value = append(s.Value, int64(v))
				}
			} else {
				v, err := r.readVarint()
				if err != nil {
					return nil, err
				}
				s.Value = append(s.Value, int64(v))
			}
		case 3:
			b, err := r.readBytes()
			if err != nil {
				return nil, err
			}
			lbl, err := unmarshalLabel(b)
			if err != nil {
				return nil, err
			}
			s.Label = append(s.Label, lbl)
		default:
			if err := r.skipField(wireType); err != nil {
				return nil, err
			}
		}
	}
	return s, nil
}

func unmarshalMapping(data []byte) (*pprofMapping, error) {
	m := &pprofMapping{}
	r := protoReader{data: data}
	for !r.eof() {
		tag, err := r.readVarint()
		if err != nil {
			return nil, err
		}
		fieldNum := int(tag >> 3)
		wireType := int(tag & 0x7)
		switch fieldNum {
		case 1:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			m.ID = v
		case 2:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			m.MemoryStart = v
		case 3:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			m.MemoryLimit = v
		case 4:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			m.FileOffset = v
		case 5:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			m.Filename = int64(v)
		case 6:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			m.BuildID = int64(v)
		case 7:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			m.HasFunctions = v != 0
		case 8:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			m.HasFilenames = v != 0
		case 9:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			m.HasLineNumbers = v != 0
		case 10:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			m.HasInlineFrames = v != 0
		default:
			if err := r.skipField(wireType); err != nil {
				return nil, err
			}
		}
	}
	return m, nil
}

func unmarshalLine(data []byte) (pprofLine, error) {
	var ln pprofLine
	r := protoReader{data: data}
	for !r.eof() {
		tag, err := r.readVarint()
		if err != nil {
			return ln, err
		}
		fieldNum := int(tag >> 3)
		wireType := int(tag & 0x7)
		switch fieldNum {
		case 1:
			v, err := r.readVarint()
			if err != nil {
				return ln, err
			}
			ln.FunctionID = v
		case 2:
			v, err := r.readVarint()
			if err != nil {
				return ln, err
			}
			ln.Line = int64(v)
		case 3:
			v, err := r.readVarint()
			if err != nil {
				return ln, err
			}
			ln.Column = int64(v)
		default:
			if err := r.skipField(wireType); err != nil {
				return ln, err
			}
		}
	}
	return ln, nil
}

func unmarshalLocation(data []byte) (*pprofLocation, error) {
	loc := &pprofLocation{}
	r := protoReader{data: data}
	for !r.eof() {
		tag, err := r.readVarint()
		if err != nil {
			return nil, err
		}
		fieldNum := int(tag >> 3)
		wireType := int(tag & 0x7)
		switch fieldNum {
		case 1:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			loc.ID = v
		case 2:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			loc.MappingID = v
		case 3:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			loc.Address = v
		case 4:
			b, err := r.readBytes()
			if err != nil {
				return nil, err
			}
			ln, err := unmarshalLine(b)
			if err != nil {
				return nil, err
			}
			loc.Line = append(loc.Line, ln)
		case 5:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			loc.IsFolded = v != 0
		default:
			if err := r.skipField(wireType); err != nil {
				return nil, err
			}
		}
	}
	return loc, nil
}

func unmarshalFunction(data []byte) (*pprofFunction, error) {
	fn := &pprofFunction{}
	r := protoReader{data: data}
	for !r.eof() {
		tag, err := r.readVarint()
		if err != nil {
			return nil, err
		}
		fieldNum := int(tag >> 3)
		wireType := int(tag & 0x7)
		switch fieldNum {
		case 1:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			fn.ID = v
		case 2:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			fn.Name = int64(v)
		case 3:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			fn.SystemName = int64(v)
		case 4:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			fn.Filename = int64(v)
		case 5:
			v, err := r.readVarint()
			if err != nil {
				return nil, err
			}
			fn.StartLine = int64(v)
		default:
			if err := r.skipField(wireType); err != nil {
				return nil, err
			}
		}
	}
	return fn, nil
}

// roundSplit distributes an integer total across weights, preserving exact sum.
func roundSplit(total int64, weights []float64) []int64 {
	n := len(weights)
	out := make([]int64, n)
	if n == 0 || total == 0 {
		return out
	}
	var sumW float64
	for _, w := range weights {
		if w > 0 {
			sumW += w
		}
	}
	if sumW <= 0 {
		base := total / int64(n)
		rem := total - base*int64(n)
		for i := range n {
			out[i] = base
			if int64(i) < rem {
				out[i]++
			}
		}
		return out
	}
	var assigned int64
	for i, w := range weights {
		if i == n-1 {
			out[i] = total - assigned
		} else {
			v := int64(math.Round(float64(total) * (w / sumW)))
			out[i] = v
			assigned += v
		}
	}
	return out
}
