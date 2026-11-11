import pytest

from marketnlp.sec import SecEdgarClient


def test_sec_client_requires_contact_email_before_network_call():
    with pytest.raises(ValueError, match="contact email"):
        SecEdgarClient("anonymous-script").submissions("320193")
