import time
import warnings
from asyncio import wait_for
from http import HTTPStatus
from typing import Annotated
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import RedirectResponse
from playwright.async_api import Cookie, Response
from playwright_captcha import CaptchaType

from src.consts import CHALLENGE_TITLES
from src.models import (
    HealthcheckResponse,
    LinkRequest,
    LinkResponse,
    Solution,
)
from src.utils import CamoufoxDepClass, TimeoutTimer, get_camoufox, logger

warnings.filterwarnings("ignore", category=SyntaxWarning)


router = APIRouter()

CamoufoxDep = Annotated[CamoufoxDepClass, Depends(get_camoufox)]


@router.get("/", include_in_schema=False)
def read_root():
    """Redirect to /docs."""
    logger.debug("Redirecting to /docs")
    return RedirectResponse(url="/docs", status_code=301)


@router.get("/health")
async def health_check(sb: CamoufoxDep):
    """Health check endpoint."""
    health_check_request = await read_item(
        LinkRequest.model_construct(url="https://google.com"),
        sb,
    )

    if health_check_request.solution.status != HTTPStatus.OK:
        raise HTTPException(
            status_code=500,
            detail="Health check failed",
        )

    return HealthcheckResponse(user_agent=health_check_request.solution.user_agent)


@router.post("/v1")
async def read_item(request: LinkRequest, dep: CamoufoxDep) -> LinkResponse:
    """Handle POST requests."""
    start_time = int(time.time() * 1000)

    timer = TimeoutTimer(duration=request.max_timeout)

    request.url = request.url.replace('"', "").strip()
    try:
        page_request = await dep.page.goto(
            request.url, timeout=timer.remaining() * 1000
        )
        status = page_request.status if page_request else HTTPStatus.OK
        await dep.page.wait_for_load_state(
            state="domcontentloaded", timeout=timer.remaining() * 1000
        )
        await dep.page.wait_for_load_state(
            "networkidle", timeout=timer.remaining() * 1000
        )

        if await dep.page.title() in CHALLENGE_TITLES:
            logger.info("Challenge detected, attempting to solve...")
            # Solve the captcha
            await wait_for(
                dep.solver.solve_captcha(  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
                    captcha_container=dep.page,
                    captcha_type=CaptchaType.CLOUDFLARE_INTERSTITIAL,
                    wait_checkbox_attempts=1,
                    wait_checkbox_delay=0.5,
                ),
                timeout=timer.remaining(),
            )
            status = HTTPStatus.OK
            logger.debug("Challenge solved successfully.")
    except TimeoutError as e:
        logger.error("Timed out while solving the challenge")
        raise HTTPException(
            status_code=408,
            detail="Timed out while solving the challenge",
        ) from e

    cookies = await _collect_cookies(dep, request.url, page_request)

    return LinkResponse(
        message="Success",
        solution=Solution(
            user_agent=await dep.page.evaluate("navigator.userAgent"),
            url=dep.page.url,
            status=status,
            cookies=cookies,
            headers=page_request.headers if page_request else {},
            response=await dep.page.content(),
        ),
        start_timestamp=start_time,
    )


async def _collect_cookies(
    dep: CamoufoxDepClass,
    request_url: str,
    page_request: Response | None,
) -> list[Cookie]:
    """Collect cookies from the browser context, scoped to the target URL.

    Playwright's ``context.cookies()`` (no arguments) only returns cookies
    that the browser stored during page execution. Some sites — especially
    those behind AWS WAF or similar protections — set critical cookies via
    ``Set-Cookie`` response headers that the headless browser context does
    not always persist (e.g. ``HttpOnly`` + ``Secure`` cookies on first
    navigation).

    To ensure no cookies are lost this helper:
    1. Calls ``context.cookies(url)`` with the target URL so Playwright
       filters by the correct domain/path scope.
    2. If the navigation response contained ``Set-Cookie`` headers whose
       cookies are *not* already in the context cookie jar, it parses
       them and injects them via ``context.add_cookies`` so that
       subsequent calls (and the returned list) include them.
    """
    parsed = urlparse(request_url)
    target_domain = parsed.hostname or ""

    # 1. Get cookies scoped to the target URL
    cookies = await dep.context.cookies(request_url)
    cookie_names = {c["name"] for c in cookies}

    # 2. Parse Set-Cookie headers from the navigation response
    if page_request is not None:
        all_headers = await page_request.all_headers()
        set_cookie_raw = all_headers.get("set-cookie", "")

        if set_cookie_raw:
            injected = _inject_missing_cookies(
                set_cookie_raw,
                target_domain,
                cookie_names,
            )
            if injected:
                await dep.context.add_cookies(injected)
                logger.debug(
                    "Injected %d missing cookies from Set-Cookie headers: %s",
                    len(injected),
                    [c["name"] for c in injected],
                )
                # Re-fetch so the returned list is complete
                cookies = await dep.context.cookies(request_url)

    logger.debug(
        "Collected %d cookies for %s: %s",
        len(cookies),
        target_domain,
        [c["name"] for c in cookies],
    )
    return cookies


def _inject_missing_cookies(
    set_cookie_raw: str,
    target_domain: str,
    existing_names: set[str],
) -> list[Cookie]:
    """Parse a raw ``Set-Cookie`` header string and return Playwright
    ``Cookie`` dicts for any cookies not already present in
    *existing_names*.

    The raw value may contain multiple cookies separated by newlines
    (Playwright concatenates them).
    """
    to_inject: list[Cookie] = []

    for cookie_str in set_cookie_raw.split("\n"):
        cookie_str = cookie_str.strip()
        if not cookie_str:
            continue

        parts = cookie_str.split(";")
        if not parts:
            continue

        # First part is name=value
        name_value = parts[0].strip()
        if "=" not in name_value:
            continue

        name, _, value = name_value.partition("=")
        name = name.strip()
        value = value.strip()

        if not name or name in existing_names:
            continue

        # Parse attributes
        attrs: dict[str, str] = {}
        for attr in parts[1:]:
            attr = attr.strip()
            if "=" in attr:
                k, _, v = attr.partition("=")
                attrs[k.strip().lower()] = v.strip()
            else:
                attrs[attr.lower()] = ""

        # Skip cookies that are being deleted
        max_age = attrs.get("max-age", "")
        if max_age and max_age.lstrip("-").isdigit() and int(max_age) <= 0:
            continue

        # Build the Playwright cookie dict
        domain = attrs.get("domain", target_domain)
        if not domain.startswith("."):
            domain = f".{domain}"

        cookie: Cookie = {
            "name": name,
            "value": value,
            "domain": domain,
            "path": attrs.get("path", "/"),
            "expires": -1,  # session cookie unless max-age/expires present
            "httpOnly": "httponly" in attrs,
            "secure": "secure" in attrs,
            "sameSite": _parse_samesite(attrs.get("samesite", "")),
        }

        # Compute expiry from max-age if available
        if max_age and max_age.isdigit():
            cookie["expires"] = time.time() + int(max_age)

        to_inject.append(cookie)
        existing_names.add(name)

    return to_inject


def _parse_samesite(val: str) -> str:
    """Normalise a SameSite attribute value to Playwright's expected casing."""
    val_lower = val.lower()
    if val_lower == "lax":
        return "Lax"
    if val_lower == "strict":
        return "Strict"
    if val_lower == "none":
        return "None"
    return "Lax"  # default
