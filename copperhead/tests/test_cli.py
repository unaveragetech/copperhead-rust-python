import copperhead as cp
from copperhead.cli import main


def test_version(capsys):
    try:
        main(["--version"])
    except SystemExit as e:
        assert e.code == 0
    assert cp.__version__ in capsys.readouterr().out


def test_doctor(capsys):
    rc = main(["doctor"])
    out = capsys.readouterr().out
    assert "rustc:" in out and "cache:" in out
    assert rc == (0 if cp.rust_available() else 1)


def test_cache_info(capsys):
    assert main(["cache", "info"]) == 0
    assert "files" in capsys.readouterr().out


def test_help(capsys):
    assert main([]) == 0
    assert "doctor" in capsys.readouterr().out
