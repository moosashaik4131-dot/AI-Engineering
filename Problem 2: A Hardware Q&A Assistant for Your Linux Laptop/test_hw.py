import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hw_assistant as H

H.FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
H.discover()

def ask(q, s=None):
    return H.offline_answer(s or H.Session(), q)

def test_ram_upgrade_matches_assignment_example():
    a = ask("Can I add more RAM, and how much?")
    assert "16 GB installed in 1 of 2 slots" in a and "up to 64 GB" in a and "up to 32 GB" in a

def test_nvme_detected():
    assert "NVMe SSD" in ask("Is my SSD NVMe?")

def test_followup_gpu_uses_same_session():
    s = H.Session(); ask("How much RAM do I have?", s)
    assert "GeForce RTX 3050" in ask("and what about the GPU?", s)

def test_unknown_tool_and_injection_rejected():
    assert not H.execute_tool("run_command", {"cmd": "dmidecode; rm -rf /"})["ok"]
    assert not H.execute_tool("get_cpu_info", {"extra": "; rm -rf /"})["ok"]
    assert not H.execute_tool("get_memory_topology", {"include_empty_slots": "yes"})["ok"]

def test_no_hallucination_when_data_missing():
    H.FIXTURES = Path("/nonexistent")
    try:
        out = ask("What is my battery health and cpu?")
    finally:
        H.FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
    assert "can't determine" in out.lower() or "cannot determine" in out.lower()

def test_dmidecode_parser_handles_empty_slot_and_units():
    d = H.parse_dmi_memory((H.FIXTURES / "get_memory_topology.txt").read_text())
    assert (d["total_slots"], d["used_slots"], d["free_slots"], d["maximum_capacity_gib"]) == (2, 1, 1, 64.0)
    assert H.to_bytes("8192 MB") == 8 * 1024**3

def test_session_cache_avoids_second_execution(monkeypatch):
    calls = []
    orig = H.execute_tool
    monkeypatch.setattr(H, "execute_tool", lambda n, a=None: (calls.append(n), orig(n, a))[1])
    s = H.Session(); s.call("get_cpu_info"); s.call("get_cpu_info")
    assert calls == ["get_cpu_info"]
