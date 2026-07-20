"""SonoBox subprocess lifecycle: launch/kill, WAV finalization waits, and header repair."""
import os
import shutil
import subprocess
import time
import signal


def repair_wav_header(path: str, search_window: int = 4096) -> None:
    """
    Defensive fixup for a SonoBox recording whose WAV header isn't at offset 0
    — observed occasionally (root cause not fully isolated; Minim's WavWriter
    is third-party/compiled). The file otherwise looks well-formed once the
    real 'RIFF....WAVE' header is found, just preceded by some stray bytes,
    so strip everything before it. No-op if the file already starts cleanly.
    """
    try:
        with open(path, "rb") as f:
            head = f.read(search_window)
        if head[:4] == b"RIFF":
            return
        idx = head.find(b"RIFF")
        if idx <= 0:
            print(f"⚠️  {path} doesn't start with RIFF and no header found in the first {search_window} bytes; leaving as-is")
            return
        print(f"🔧 Repairing WAV header in {path} (stripping {idx} leading bytes before RIFF)")
        with open(path, "rb") as f:
            data = f.read()
        with open(path, "wb") as f:
            f.write(data[idx:])
    except Exception as e:
        print(f"⚠️  Could not check/repair WAV header for {path}: {e}")


def wait_for_recording_finalized(recording_path: str, *, poll_interval: float = 0.5, stable_reads_required: int = 3, max_polls: int = 30, grace_period: float = 1.5) -> None:
    """
    Poll until a SonoBox recording's file size has been stable for several
    consecutive reads (WAV finalized), then wait an extra grace period.

    Minim's WavWriter streams samples then seeks back to rewrite the RIFF
    header once recording stops; killing the process mid-rewrite corrupts
    that header. Requiring several consecutive stable readings (not just one
    match) plus a grace period avoids killing during that rewrite window.
    """
    prev_size = -1
    stable_count = 0
    for _ in range(max_polls):
        time.sleep(poll_interval)
        if os.path.exists(recording_path):
            size = os.path.getsize(recording_path)
            if size > 0 and size == prev_size:
                stable_count += 1
                if stable_count >= stable_reads_required:
                    print(f"🎙️  Recording finalized ({size} bytes)")
                    break
            else:
                stable_count = 0
            prev_size = size
    time.sleep(grace_period)


def wait_for_process_group_exit(process, *, timeout: float = 5.0, poll_interval: float = 0.2) -> None:
    """
    Actively wait until a process's group has fully exited (not just signaled).

    kill_process_processing() sends SIGTERM/SIGKILL but can return before the
    OS has fully torn the process down. This matters when a second SonoBox
    instance is about to start on the same staging path (the
    "sonobox_proximity_rate" sub-pass): if the first process is still alive
    when the second starts, their writes to inference/recording.wav
    interleave and corrupt the WAV header.
    """
    try:
        pgid = os.getpgid(process.pid)
    except (OSError, ProcessLookupError):
        return  # already gone
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            os.killpg(pgid, 0)
        except (OSError, ProcessLookupError):
            return
        time.sleep(poll_interval)
    print(f"⚠️  Process group did not fully exit within {timeout}s")


def finalize_simulator_and_recording(simulator_process, *, staging_recording_path: str, run_folder_path: str, staging_log_path: str = "sonobox.log", log_name: str = "sonobox.log") -> None:
    """
    End-of-run SonoBox lifecycle: wait for the recording to finalize, kill the
    simulator, archive its log into the run folder, and repair the recording's
    WAV header if needed. Bundles the sequence every sonification pass needs
    after its frame loop ends.
    """
    wait_for_recording_finalized(staging_recording_path)
    kill_process_processing(simulator_process)

    if os.path.exists(staging_log_path):
        shutil.move(staging_log_path, os.path.join(run_folder_path, log_name))
    if os.path.exists(staging_recording_path):
        repair_wav_header(staging_recording_path)


def kill_process_processing(simulator_process):
    """
    Forcefully terminate SonoBox (a Processing/Java subprocess): SIGTERM its
    whole process group, escalate to SIGKILL if it's still alive after 2s,
    then pkill any stray java/Sonobox processes as a last resort. Prefer
    finalize_simulator_and_recording() for the full end-of-run sequence.
    """
    try:
        simulator_pid = simulator_process.pid
        simulator_pgid = os.getpgid(simulator_pid)
        print(f"🔄 Terminating Processing/Java simulator (PID: {simulator_pid}, PGID: {simulator_pgid})")
        
        # Step 1: Kill the entire process group immediately (Java apps need this)
        try:
            os.killpg(simulator_pgid, signal.SIGTERM)
            print("📡 Sent SIGTERM to process group")
            time.sleep(2)
            
            # Check if process group is still alive
            try:
                os.killpg(simulator_pgid, 0)  # Test if group exists
                print("⚠️  Process group still alive, escalating to SIGKILL")
                os.killpg(simulator_pgid, signal.SIGKILL)
                time.sleep(1)
            except (OSError, ProcessLookupError):
                print("✅ Process group terminated successfully")
                
        except (OSError, ProcessLookupError):
            print("✅ Process group already terminated")
            
        # Step 2: Specifically kill Java processes related to our simulator
        print("🔍 Killing any remaining Java/Processing processes...")
        java_kill_commands = [
            "pkill -f 'java.*processing_sonobox'",  # Java process running our app
            "pkill -f 'java.*Sonobox'",              # Alternative naming
            "pkill -f 'processing.*Sonobox'",         # Processing-specific
            "pkill -f 'MacOS/Sonobox'",              # macOS app bundle
        ]
        
        for cmd in java_kill_commands:
            try:
                result = os.system(f"{cmd} 2>/dev/null")
                if result == 0:
                    print(f"✅ Killed processes with: {cmd}")
            except:
                pass
                
        # Step 3: Final verification and cleanup
        time.sleep(1)
        try:
            simulator_process.poll()  # Update return code
            if simulator_process.returncode is None:
                print("⚠️  Main process still running, forcing kill")
                simulator_process.kill()
                simulator_process.wait(timeout=2)
            print("✅ Simulator termination completed")
        except subprocess.TimeoutExpired:
            print("❌ WARNING: Some processes may still be running")
            # Nuclear option for stubborn Java processes
            os.system("pkill -9 -f 'java.*processing' 2>/dev/null")
            os.system("pkill -9 -f 'Sonobox' 2>/dev/null")
            
    except Exception as e:
        print(f"❌ Error during termination: {e}")
        # Emergency cleanup
        os.system("pkill -9 -f 'java.*processing' 2>/dev/null")
        os.system("pkill -9 -f 'processing.*Sonobox' 2>/dev/null")
        os.system("pkill -9 -f 'Sonobox' 2>/dev/null")