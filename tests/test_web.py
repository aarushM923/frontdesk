from frontdesk.web.routes import pretty_phone


def test_pretty_phone() -> None:
    assert pretty_phone("+18554634568") == "(855) 463-4568"
    assert pretty_phone("+442071234567") == "+442071234567"
