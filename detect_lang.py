#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

# Use Whisper (OpenAI) for language detection
import whisper

def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDERR:\n{p.stderr}")
    return p.stdout.strip()

def ffprobe_duration(path):
    out = run([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "format=duration",
        "-of", "json", path
    ])
    data = json.loads(out)
    # duration sometimes comes under "format" or stream—prefer format
    dur = None
    if "format" in data and "duration" in data["format"]:
        dur = float(data["format"]["duration"])
    if dur is None:
        # fallback (rare)
        out = run([
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", path
        ])
        dur = float(out)
    return max(0.0, dur)

def find_non_silent_segment(src, duration, min_duration=30.0, verbose=True):
    """Find a non-silent audio segment using ffmpeg's silencedetect filter.
    Returns (start_time, segment_duration) for the best non-silent segment.
    """
    # Use silencedetect to find silent periods
    # silence_threshold: -40dB (adjust if needed), silence_duration: 2s minimum
    cmd = [
        "ffmpeg", "-hide_banner", "-i", src,
        "-af", "silencedetect=noise=-40dB:duration=2",
        "-f", "null", "-"
    ]
    if verbose:
        print(f"Running command: {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        # silencedetect outputs to stderr, not stdout
        stderr_lines = result.stderr.split('\n')
        
        # Parse silence intervals from stderr
        silence_intervals = []
        current_start = None
        
        for line in stderr_lines:
            line = line.strip()
            if 'silence_start:' in line:
                # Extract timestamp from: [silencedetect @ 0x...] silence_start: 669.777562
                try:
                    start_time = float(line.split('silence_start:')[1].strip())
                    current_start = start_time
                    if verbose:
                        print(f"Found silence start: {start_time:.3f}")
                except (ValueError, IndexError):
                    continue
            elif 'silence_end:' in line and current_start is not None:
                # Extract timestamp from: [silencedetect @ 0x...] silence_end: 672.123456
                try:
                    end_time = float(line.split('silence_end:')[1].split('|')[0].strip())
                    silence_intervals.append((current_start, end_time))
                    if verbose:
                        print(f"Found silence interval: {current_start:.3f} - {end_time:.3f}")
                    current_start = None
                except (ValueError, IndexError):
                    continue
        
        if verbose:
            print(f"Found {len(silence_intervals)} silence intervals")
        
        # Handle case where file ends in silence (silence_start without silence_end)
        if current_start is not None:
            # File ends in silence
            silence_intervals.append((current_start, duration))
            if verbose:
                print(f"File ends in silence: {current_start:.3f} - {duration:.3f}")
        
        # Find the best non-silent segment
        if not silence_intervals:
            # No silence detected, use original logic
            if verbose:
                print("No silence detected, using fallback logic")
            return get_fallback_segment(duration, min_duration)
        
        # Create list of non-silent intervals
        non_silent_intervals = []
        last_end = 0.0
        
        if verbose:
            print("Silence intervals found:")
        for silence_start, silence_end in sorted(silence_intervals):
            if verbose:
                print(f"  Silence: {silence_start:.3f} - {silence_end:.3f}")
            if silence_start > last_end:
                non_silent_intervals.append((last_end, silence_start))
                if verbose:
                    print(f"  Non-silent: {last_end:.3f} - {silence_start:.3f} (duration: {silence_start - last_end:.3f})")
            last_end = silence_end
        
        # Add final segment if there's content after last silence
        if last_end < duration:
            non_silent_intervals.append((last_end, duration))
            if verbose:
                print(f"  Non-silent: {last_end:.3f} - {duration:.3f} (duration: {duration - last_end:.3f})")
        
        if verbose:
            print(f"Found {len(non_silent_intervals)} non-silent intervals")
        
        # Find best non-silent segment (prefer longer segments)
        best_segment = None
        best_score = 0
        
        for i, (start, end) in enumerate(non_silent_intervals):
            segment_duration = end - start
            if verbose:
                print(f"  Segment {i+1}: {start:.3f} - {end:.3f} (duration: {segment_duration:.3f})")
            if segment_duration >= 5.0:  # At least 5 seconds of non-silent audio
                # Score based on duration and position preference
                score = min(segment_duration, min_duration)
                if segment_duration >= min_duration:
                    score += 10  # Bonus for segments long enough for full extraction
                if verbose:
                    print(f"    Score: {score:.1f}")
                
                if score > best_score:
                    best_score = score
                    best_segment = (start, end)
                    if verbose:
                        print(f"    New best segment!")
        
        if best_segment:
            start, end = best_segment
            available_duration = end - start
            if available_duration >= min_duration:
                # Can extract full duration, center it in the segment
                extract_start = start + max(0, (available_duration - min_duration) / 2)
                if verbose:
                    print(f"Extracting {min_duration}s segment from {extract_start:.3f} to {extract_start + min_duration:.3f}")
                return extract_start, min_duration
            else:
                # Use what we have
                if verbose:
                    print(f"Using available segment from {start:.3f} to {end:.3f} (duration: {available_duration:.3f})")
                return start, available_duration
        else:
            if verbose:
                print("No suitable non-silent segments found, using fallback logic")
        
    except (subprocess.CalledProcessError, ValueError, IndexError):
        # Fall back to original logic if silence detection fails
        if verbose:
            print("Silence detection failed or no valid segments found, using fallback logic")
        pass
    
    return get_fallback_segment(duration, min_duration)

def get_fallback_segment(duration, min_duration=30.0):
    """Original segment selection logic as fallback."""
    if duration >= 330.0:
        return 300.0, min_duration
    elif duration >= min_duration:
        start = max(0.0, (duration / 2.0) - (min_duration / 2.0))
        return start, min_duration
    else:
        return 0.0, duration

def extract_segment(src, dst_wav, duration, verbose=True):
    """Extract a segment with priority on non-silent audio:
       - First, try to find a 30s non-silent segment
       - Fall back to original rules if no good non-silent segment found
    """
    if verbose:
        print("finding non-silent segment")
    start, extract_dur = find_non_silent_segment(src, duration, verbose=verbose)

    # Extract to mono wav 16k for fast language detection
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}",
        "-i", src,
        "-t", f"{extract_dur:.3f}",
        "-ac", "1",
        "-ar", "16000",
        "-vn",
        "-f", "wav",
        dst_wav
    ]
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def main():
    ap = argparse.ArgumentParser(description="Extract a 30s segment and detect language with Whisper.")
    ap.add_argument("input", help="Path to input video/audio file")
    ap.add_argument("--model", default=os.environ.get("WHISPER_MODEL", "small"),
                    help="Whisper model size (tiny, base, small, medium, large). Default: small")
    ap.add_argument("--print-json", action="store_true", help="Print JSON output instead of plain code")
    args = ap.parse_args()

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        print("ffmpeg/ffprobe not found in PATH", file=sys.stderr)
        sys.exit(2)

    duration = ffprobe_duration(args.input)

    with tempfile.TemporaryDirectory() as tmpd:
        seg = os.path.join(tmpd, "clip.wav")
        extract_segment(args.input, seg, duration, verbose=not args.print_json)

        # Suppress whisper output when in JSON mode
        if args.print_json:
            # Redirect stdout and stderr to suppress whisper's progress bars and messages
            original_stdout = sys.stdout
            original_stderr = sys.stderr
            sys.stdout = open(os.devnull, 'w')
            sys.stderr = open(os.devnull, 'w')
        
        try:
            # Load whisper model (CPU); if you mount CUDA, it'll use it automatically
            model = whisper.load_model(args.model)
            # We only need language: run just enough to trigger detection.
            # Using transcribe gives us "language" in the result (without translation).
            result = model.transcribe(seg, task="transcribe", verbose=False, fp16=False)
        finally:
            if args.print_json:
                # Restore stdout and stderr
                sys.stdout.close()
                sys.stderr.close()
                sys.stdout = original_stdout
                sys.stderr = original_stderr

        lang_code = result.get("language")
        out = {
            "language_code": lang_code,
            "model": args.model,
            "probe_duration_seconds": duration
        }
        if args.print_json:
            print(json.dumps(out))
        else:
            print(lang_code or "")

if __name__ == "__main__":
    main()
