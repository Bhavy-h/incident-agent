import re
import stat

from incident_agent.redact import Redactor, load_salt

SALT = b"s" * 32
TOK = re.compile(r"<(IP|USER|HOST|EMAIL|MAC)_[0-9a-f]{8}>")


def test_ip_is_pseudonymised_consistently():
    r = Redactor(SALT)
    a = r.redact("from 10.1.2.3 port 22")
    b = r.redact("again 10.1.2.3")
    assert "10.1.2.3" not in a
    assert TOK.search(a).group(0) == TOK.search(b).group(0)


def test_tokens_independent_of_order_and_instance():
    r1, r2 = Redactor(SALT), Redactor(SALT)
    r1.redact("1.1.1.1"); x = r1.redact("2.2.2.2")
    y = r2.redact("2.2.2.2")
    assert x == y


def test_different_salt_gives_different_tokens():
    assert Redactor(SALT).redact("8.8.8.8") != Redactor(b"t" * 32).redact("8.8.8.8")


def test_usernames_and_system_accounts():
    r = Redactor(SALT)
    out = r.redact("Failed password for invalid user alice from 1.2.3.4 port 22")
    assert "alice" not in out and "<USER_" in out
    out = r.redact("Accepted password for bob from 1.2.3.4 port 22")
    assert "bob" not in out
    out = r.redact("session opened for user root by (uid=0)")
    assert "user root" in out
    out = r.redact("check pass; user unknown")
    assert "user unknown" in out


def test_email_host_and_user_at_host():
    r = Redactor(SALT)
    out = r.redact("mail to jane.doe@example.com via smtp.example.com")
    assert "jane.doe" not in out and "example.com" not in out
    out = r.redact("[LeaseRenewer:msrabi@msra-sa-41:9000]")
    assert "msrabi" not in out


def test_java_packages_and_identity_hashes_untouched():
    r = Redactor(SALT)
    line = "java.io.IOException at org.apache.hadoop.ipc.Client FastLeaderElection@774"
    assert r.redact(line) == line


def test_reveal_round_trip_is_local():
    r = Redactor(SALT)
    red = r.redact("rhost=203.0.113.9 user=carol")
    assert "203.0.113.9" not in red and "carol" not in red
    assert r.reveal(red) == "rhost=203.0.113.9 user=carol"


def test_salt_file_created_private(tmp_path):
    p = tmp_path / "salt"
    s1 = load_salt(p)
    assert load_salt(p) == s1 and len(s1) == 32
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
