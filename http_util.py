"""
http_util.py
------------
One place for web requests, with friendly error messages.
`requests` is imported inside the functions so the rest of the project (and
the tests) work without it.
"""


class ServiceError(Exception):
    """A web service failed. The message is safe to show to the user."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def _check(response):
    code = response.status_code
    if code in (401, 403):
        raise ServiceError("The API key was rejected. Check that it is correct "
                           "and active.", code)
    if code == 404:
        raise ServiceError("The service did not find what was asked. For AI "
                           "models, check the model name in the sidebar.", code)
    if code == 429:
        raise ServiceError("Too many requests or the free quota is finished. "
                           "Please try again later.", code)
    if code >= 400:
        raise ServiceError(f"The service returned an error (code {code}).", code)
    return response


def _handle(response):
    _check(response)
    try:
        return response.json()
    except ValueError:
        raise ServiceError("The service sent an unreadable answer.", response.status_code)


def _send(method, url, **kwargs):
    import requests
    try:
        return requests.request(method, url, **kwargs)
    except requests.exceptions.Timeout:
        raise ServiceError("The service took too long to answer.")
    except requests.exceptions.RequestException:
        raise ServiceError("Could not connect. Please check your internet connection.")


def get_json(url, params=None, headers=None, timeout=20):
    return _handle(_send("GET", url, params=params, headers=headers, timeout=timeout))


def get_text(url, params=None, headers=None, timeout=20):
    return _check(_send("GET", url, params=params, headers=headers, timeout=timeout)).text


def post_json(url, payload, headers=None, params=None, timeout=60):
    return _handle(_send("POST", url, json=payload, headers=headers, params=params,
                         timeout=timeout))


def post_multipart(url, files, data=None, headers=None, timeout=90):
    """Upload a file (for speech-to-text) and return the JSON answer."""
    return _handle(_send("POST", url, files=files, data=data, headers=headers,
                         timeout=timeout))
