import pytest

from smartcrop import auth


def test_hash_is_salted_and_verifies():
    a = auth.hash_password("correct horse")
    b = auth.hash_password("correct horse")
    assert a != b
    assert auth.verify_password("correct horse", a)
    assert not auth.verify_password("wrong", a)


def test_verify_rejects_legacy_unsalted_sha256():
    legacy = "5e884898da28047151d0e56f8dc6292773603d0d6aabbdd62a11ef721d1542d8"
    assert not auth.verify_password("password", legacy)


def test_user_store_flow(tmp_path):
    store = auth.UserStore(tmp_path / "users.db")
    store.create_user("Asha", "longenough")
    assert store.authenticate("asha", "longenough")  # usernames are case-insensitive
    assert not store.authenticate("Asha", "nope-nope")
    assert not store.authenticate("ghost", "longenough")
    users = store.list_users()
    assert [u[0] for u in users] == ["Asha"]
    assert all("pbkdf2" not in str(field) for row in users for field in row)


def test_duplicate_and_weak_signups_rejected(tmp_path):
    store = auth.UserStore(tmp_path / "users.db")
    store.create_user("ravi", "longenough")
    with pytest.raises(ValueError, match="taken"):
        store.create_user("RAVI", "longenough")
    with pytest.raises(ValueError, match="at least"):
        store.create_user("meena", "short")
    with pytest.raises(ValueError, match="required"):
        store.create_user("   ", "longenough")


def test_admin_disabled_without_password():
    assert not auth.check_admin("admin", "", None)
    assert not auth.check_admin("admin", "anything", "")
    assert auth.check_admin("admin", "s3cret-pass", "s3cret-pass")
    assert not auth.check_admin("admin", "guess", "s3cret-pass")
