#!/usr/bin/env python3
"""
Resource Monitor — Track CPU/Memory/Disk/Network per parallel lane
=====================================================================
Monitors N background processes (bot lanes) and logs:
- CPU % per process + system-wide
- RSS/VMS memory per process  
- Disk I/O (reads/writes bytes)
- Network I/O (bytes sent/received)
- Open file descriptors
- Child process tree

Outputs:
  - Live stats to stdout (JSON lines for pipeline consumption)
  - Summary to .resource-report.json when all done
  - Per-lane time-series to .resource-timeseries.jsonl

Usage:
  # Standalone: monitor PIDs
  python3 scripts/iter_resource_monitor.py --pids 12345 67890 11111
  
  # From iter_parallel.py: auto-detected via .parallel-runs.json
  python3 scripts/iter_resource_monitor.py
  
  # With custom interval and output
  python3 scripts/iter_resource_monitor.py --interval 5 --output-dir /tmp/resmon
"""
import argparse
import json
import os
import psutil
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT
PARALLEL_STATE_PATH = PROJECT_ROOT / ".parallel-runs.json"


def get_process_info(pid: int) -> Dict[str, Any]:
    """Collect detailed metrics for a single process."""
    try:
        p = psutil.Process(pid)
        with p.oneshot():
            mem = p.memory_info()
            cpu_percent = p.cpu_percent(interval=0.1)
            io = p.io_counters() if hasattr(p, 'io_counters') else None
            num_fds = p.num_fds() if hasattr(p, 'num_fds') else None
            num_threads = p.num_threads() if hasattr(p, 'num_threads') else None
            
            # Get children (subprocesses spawned by this lane)
            children = []
            try:
                for child in p.children(recursive=True):
                    c_mem = child.memory_info()
                    children.append({
                        "pid": child.pid,
                        "name": child.name(),
                        "cpu": child.cpu_percent(interval=0.05),
                        "rss_mb": round(c_mem.rss / 1024 / 1024, 1),
                        "status": child.status(),
                    })
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            
            return {
                "pid": pid,
                "name": p.name(),
                "status": p.status(),
                "cpu_pct": round(cpu_percent, 1),
                "rss_mb": round(mem.rss / 1024 / 1024, 1),
                "vms_mb": round(mem.vms / 1024 / 1024, 1),
                "mem_pct": round(p.memory_percent(), 1),
                "io_read_mb": round(io.read_bytes / 1024 / 1024, 2) if io else None,
                "io_write_mb": round(io.write_bytes / 1024 / 1024, 2) if io else None,
                "num_fds": num_fds,
                "num_threads": num_threads,
                "create_time": p.create_time(),
                "children_count": len(children),
                "children": children[:10],  # cap to avoid huge payloads
            }
    except psutil.NoSuchProcess:
        return {"pid": pid, "status": "dead", "error": "NoSuchProcess"}
    except psutil.AccessDenied:
        return {"pid": pid, "status": "unknown", "error": "AccessDenied"}


def get_system_stats() -> Dict[str, Any]:
    """Collect system-wide resource stats."""
    mem = psutil.virtual_memory()
    swap = psutil.swap_memory()
    cpu_percent = psutil.cpu_percent(interval=0.1)
    disk = psutil.disk_usage(PROJECT_ROOT.root or '/')
    
    # Network I/O since boot (we compute deltas between samples)
    net = psutil.net_io_counters()
    load_avg = os.getloadavg() if hasattr(os, 'getloadavg') else (0, 0, 0)
    
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cpu_pct_system": round(cpu_percent, 1),
        "load_1m": round(load_avg[0], 2),
        "load_5m": round(load_avg[1], 2),
        "load_15m": round(load_avg[2], 2),
        "mem_total_gb": round(mem.total / 1024**3, 2),
        "mem_used_gb": round(mem.used / 1024**3, 2),
        "mem_available_gb": round(mem.available / 1024**3, 2),
        "mem_pct": mem.percent,
        "swap_total_gb": round(swap.total / 1024**3, 2),
        "swap_used_gb": round(swap.used / 1024**3, 2),
        "swap_pct": swap.percent,
        "disk_total_gb": round(disk.total / 1024**3, 1),
        "disk_used_gb": round(disk.used / 1024**3, 1),
        "disk_pct": disk.percent,
        "net_bytes_sent": net.bytes_sent,
        "net_bytes_recv": net.bytes_recv,
        "net_packets_sent": net.packets_sent,
        "net_packets_recv": net.packets_recv,
        "process_count": len(psutil.pids()),
    }


def load_parallel_state() -> Optional[Dict]:
    """Load parallel run state to discover active lanes."""
    if PARALLEL_STATE_PATH.exists():
        try:
            data = json.loads(PARALLEL_STATE_PATH.read_text())
            return data
        except Exception:
            pass
    return None


class ResourceMonitor:
    """Monitors resource usage for a set of processes over time."""
    
    def __init__(
        self,
        lane_pids: Dict[int, Dict],  # {lane_id: {"pid": int, "profile": str, ...}}
        interval: float = 5.0,
        output_dir: Path = DEFAULT_OUTPUT_DIR,
    ):
        self.lanes = lane_pids
        self.interval = interval
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.timeseries_path = self.output_dir / ".resource-timeseries.jsonl"
        self.report_path = self.output_dir / ".resource-report.json"
        
        self.samples: List[Dict] = []
        self.start_time = time.time()
        self._stop_flag = False
    
    def stop(self):
        self._stop_flag = True
    
    def sample(self) -> Dict[str, Any]:
        """Take one sample of all lanes + system."""
        timestamp = datetime.now(timezone.utc).isoformat()
        elapsed = round(time.time() - self.start_time, 1)
        
        lane_stats = {}
        for lane_id, lane_config in self.lanes.items():
            pid = lane_config.get("pid")
            if not pid:
                continue
            info = get_process_info(pid)
            info["lane_id"] = lane_id
            info["profile"] = lane_config.get("profile", "unknown")
            info["agent_name"] = lane_config.get("agent_name", "unknown")
            lane_stats[lane_id] = info
        
        system = get_system_stats()
        
        sample = {
            "timestamp": timestamp,
            "elapsed_sec": elapsed,
            "lanes": lane_stats,
            "system": system,
        }
        
        self.samples.append(sample)
        return sample
    
    def format_live_bar(self, sample: Dict) -> str:
        """Format a single-line status bar for live monitoring."""
        elapsed = sample["elapsed_sec"]
        sys_cpu = sample["system"]["cpu_pct_system"]
        mem_used = sample["system"]["mem_used_gb"]
        mem_total = sample["system"]["mem_total_gb"]
        mem_pct = sample["system"]["mem_pct"]
        
        parts = [f"[{elapsed:.0f}s] SYS CPU:{sys_cpu}% MEM:{mem_used}/{mem_total}GB({mem_pct}%)"]
        
        for lid, lane in sorted(sample["lanes"].items()):
            profile = lane.get("profile", "?")[:12]
            cpu = lane.get("cpu_pct", "?")
            rss = lane.get("rss_mb", "?")
            status = lane.get("status", "?")
            kids = lane.get("children_count", 0)
            
            status_icon = "🟢" if status == "running" else ("🔴" if status == "dead" else "🟡")
            parts.append(f"L{lid}({profile}){status_icon} C:{cpu}% M:{rss}MB T:{kids}")
        
        return "  ".join(parts)
    
    def generate_report(self) -> Dict[str, Any]:
        """Generate final summary report from all samples."""
        if not self.samples:
            return {"error": "no samples collected"}
        
        total_duration = self.samples[-1]["elapsed_sec"]
        
        # Per-lane summaries
        lane_reports = {}
        for lane_id in self.lanes:
            lane_samples = [s["lanes"].get(lane_id, {}) for s in self.samples]
            
            # Filter out dead/error samples for averages
            alive_samples = [s for s in lane_samples if s.get("status") == "running"]
            
            if alive_samples:
                avg_cpu = sum(s.get("cpu_pct", 0) for s in alive_samples) / len(alive_samples)
                max_cpu = max((s.get("cpu_pct", 0) for s in alive_samples), default=0)
                avg_rss = sum(s.get("rss_mb", 0) for s in alive_samples) / len(alive_samples)
                max_rss = max((s.get("rss_mb", 0) for s in alive_samples), default=0)
                avg_children = sum(s.get("children_count", 0) for s in alive_samples) / len(alive_samples)
                max_children = max((s.get("children_count", 0) for s in alive_samples), default=0)
            else:
                avg_cpu = max_cpu = avg_rss = max_rss = avg_children = max_children = 0
            
            # Total I/O (last sample has cumulative values)
            last_alive = None
            for s in reversed(lane_samples):
                if s.get("status") == "running":
                    last_alive = s
                    break
            
            lane_reports[f"lane_{lane_id}"] = {
                "profile": self.lanes[lane_id].get("profile", "unknown"),
                "agent_name": self.lanes[lane_id].get("agent_name", "unknown"),
                "pid": self.lanes[lane_id].get("pid"),
                "samples_collected": len(lane_samples),
                "alive_samples": len(alive_samples),
                "avg_cpu_pct": round(avg_cpu, 1),
                "max_cpu_pct": round(max_cpu, 1),
                "avg_rss_mb": round(avg_rss, 1),
                "peak_rss_mb": round(max_rss, 1),
                "total_io_read_mb": last_alive.get("io_read_mb") if last_alive else None,
                "total_io_write_mb": last_alive.get("io_write_mb") if last_alive else None,
                "avg_children": round(avg_children, 1),
                "max_children": max_children,
                "final_status": lane_samples[-1].get("status") if lane_samples else "unknown",
            }
        
        # System-wide summary
        system_samples = [s["system"] for s in self.samples]
        avg_sys_cpu = sum(s["cpu_pct_system"] for s in system_samples) / len(system_samples)
        max_sys_cpu = max(s["cpu_pct_system"] for s in system_samples)
        max_mem_pct = max(s["mem_pct"] for s in system_samples)
        max_mem_gb = max(s["mem_used_gb"] for s in system_samples)
        
        # Network delta (last - first)
        net_sent_delta = system_samples[-1]["net_bytes_sent"] - system_samples[0]["net_bytes_sent"]
        net_recv_delta = system_samples[-1]["net_bytes_recv"] - system_samples[0]["net_bytes_recv"]
        
        report = {
            "monitor_start": self.samples[0]["timestamp"],
            "monitor_end": self.samples[-1]["timestamp"],
            "duration_sec": round(total_duration, 1),
            "total_samples": len(self.samples),
            "sample_interval_sec": self.interval,
            "num_lanes": len(self.lanes),
            "system_summary": {
                "avg_cpu_pct": round(avg_sys_cpu, 1),
                "peak_cpu_pct": round(max_sys_cpu, 1),
                "peak_memory_gb": round(max_mem_gb, 2),
                "peak_memory_pct": max_mem_pct,
                "network_sent_mb": round(net_sent_delta / 1024 / 1024, 2),
                "network_recv_mb": round(net_recv_delta / 1024 / 1024, 2),
            },
            "lanes": lane_reports,
            "timeseries_file": str(self.timeseries_path),
        }
        
        return report
    
    def save_timeseries(self):
        """Append latest sample to timeseries log."""
        with open(self.timeseries_path, 'a') as f:
            f.write(json.dumps(self.samples[-1]) + "\n")
    
    def save_report(self):
        """Write final report to JSON file."""
        report = self.generate_report()
        with open(self.report_path, 'w') as f:
            json.dump(report, f, indent=2)
        return report
    
    def run(self, timeout: Optional[float] = None) -> Dict:
        """
        Run monitoring loop until all processes exit or timeout.
        
        Returns the final report.
        """
        print(f"\n{'='*70}")
        print(f"RESOURCE MONITOR — {len(self.lanes)} lanes | interval={self.interval}s")
        print(f"Timeseries → {self.timeseries_path.name}")
        print(f"Report     → {self.report_path.name}")
        print(f"{'='*70}\n")
        
        header = "TIME       │ SYS CPU% │ MEM(GB/%)│ " + " │ ".join(
            f"L{k} CPU%/MEM(MB)" for k in sorted(self.lanes.keys())
        )
        print(header)
        print("─" * min(len(header), 78))
        
        try:
            while not self._stop_flag:
                sample = self.sample()
                
                # Print live bar
                bar = self.format_live_bar(sample)
                print(bar)
                
                # Save timeseries
                self.save_timeseries()
                
                # Check if all processes are dead
                all_dead = True
                for lid, lane in sample["lanes"].items():
                    if lane.get("status") in ("running", "sleeping"):
                        all_dead = False
                        break
                
                if all_dead and len(self.samples) > 3:  # at least 3 samples before declaring done
                    print("\n✅ All lanes finished — generating report...")
                    break
                
                # Timeout check
                if timeout and (time.time() - self.start_time) > timeout:
                    print(f"\n⏰ Monitor timeout ({timeout}s)")
                    break
                
                time.sleep(self.interval)
        
        except KeyboardInterrupt:
            print("\n\n⚠️ Interrupted — saving partial report...")
        
        # Generate and save final report
        report = self.save_report()
        
        print(f"\n{'='*70}")
        print("RESOURCE REPORT SUMMARY")
        print(f"{'='*70}")
        print(f"  Duration:      {report['duration_sec']:.0f}s ({report['duration_sec']/60:.1f}min)")
        print(f"  Samples:       {report['total_samples']}")
        print(f"  System CPU:    avg={report['system_summary']['avg_cpu_pct']}%  "
              f"peak={report['system_summary']['peak_cpu_pct']}%")
        print(f"  Peak Memory:   {report['system_summary']['peak_memory_gb']}GB "
              f"({report['system_summary']['peak_memory_pct']}%)")
        print(f"  Network:       ↑{report['system_summary']['network_sent_mb']}MB  "
              f"↓{report['system_summary']['network_recv_mb']}MB")
        
        print(f"\n  {'LANE':<8} {'PROFILE':<18} {'AVG_CPU':>8} {'PEAK_CPU':>9} "
              f"{'AVG_RSS':>8} {'PEAK_RSS':>9} {'IO_READ':>9} {'IO_WRITE':>9} {'STATUS':<10}")
        print(f"  {'─'*80}")
        
        for lane_key, lr in report["lanes"].items():
            print(f"  {lane_key:<8} {lr['profile']:<18} {lr['avg_cpu_pct']:>7.1f}% "
                  f"{lr['max_cpu_pct']:>8.1f}% {lr['avg_rss_mb']:>7.1f}MB "
                  f"{lr['peak_rss_mb']:>8.1f}MB {str(lr['total_io_read_mb'] or '-'):>8}MB "
                  f"{str(lr['total_io_write_mb'] or '-'):>8}MB {lr['final_status']:<10}")
        
        print(f"\n  📄 Full report: {self.report_path}")
        print(f"  📊 Timeseries: {self.timeseries_path}")
        
        return report


def main():
    parser = argparse.ArgumentParser(description="Resource Monitor for Parallel Bot Lanes")
    parser.add_argument("--pids", nargs="+", type=int,
                       help="PIDs to monitor (optional, auto-discovers from .parallel-runs.json)")
    parser.add_argument("--interval", type=float, default=5.0,
                       help="Sampling interval in seconds (default: 5)")
    parser.add_argument("--timeout", type=float, default=7200,
                       help="Max monitoring duration in seconds (default: 7200 = 2h)")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR),
                       help="Output directory for reports")
    args = parser.parse_args()
    
    # Discover lane PIDs
    lane_pids: Dict[int, Dict] = {}
    
    if args.pids:
        # Manual PID input — assign sequential lane IDs
        for i, pid in enumerate(args.pids):
            lane_pids[i + 1] = {"pid": pid, "profile": "manual", "agent_name": f"manual_{i+1}"}
    else:
        # Auto-discover from parallel state
        state = load_parallel_state()
        if state and "lanes" in state:
            for lane in state["lanes"]:
                lid = lane.get("id")
                pid = lane.get("pid")
                if lid and pid:
                    lane_pids[lid] = lane
        
        if not lane_pids:
            # Try to find python main.py processes
            for proc in psutil.process_iter(['pid', 'cmdline', 'name']):
                try:
                    cmdline = proc.info['cmdline']
                    if cmdline and 'main.py' in ' '.join(cmdline):
                        pid = proc.info['pid']
                        lane_id = len(lane_pids) + 1
                        profile = "unknown"
                        for arg in (cmdline or []):
                            if 'strategy_profiles/' in arg:
                                profile = arg.replace('strategy_profiles/', '').replace('.yaml', '')
                                break
                        lane_pids[lane_id] = {
                            "pid": pid,
                            "profile": profile,
                            "agent_name": f"detected_{lane_id}",
                        }
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
    
    if not lane_pids:
        print("❌ No processes found to monitor.")
        print("   Either:")
        print("   1. Pass --pids manually: python3 scripts/iter_resource_monitor.py --pids 123 456")
        print("   2. Run after iter_parallel.py (creates .parallel-runs.json)")
        print("   3. Have python main.py processes running")
        return 1
    
    print(f"Discovered {len(lane_pids)} lanes to monitor:")
    for lid, lc in lane_pids.items():
        print(f"  Lane {lid}: PID={lc.get('pid')} profile={lc.get('profile','?')} agent={lc.get('agent_name','?')}")
    
    monitor = ResourceMonitor(
        lane_pids=lane_pids,
        interval=args.interval,
        output_dir=Path(args.output_dir),
    )
    
    report = monitor.run(timeout=args.timeout)
    
    # Exit non-zero if any lane had issues
    bad_lanes = sum(1 for lr in report.get("lanes", {}).values() 
                   if lr.get("final_status") in ("failed", "dead"))
    return 1 if bad_lanes > len(report.get("lanes", {})) // 2 else 0


if __name__ == "__main__":
    sys.exit(main())
