from __future__ import annotations

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Required to actually run the bot (kielikaveri.bot.main) - left optional
    # here so scripts like import_cards, and tests, don't need a real token.
    bot_token: str = ""
    whitelist_user_ids: str = ""
    # Whose text may reach the log (plan 2026-11-20-kirjakaveri-reader, Р1):
    # the DEBUG preview of an update and an error's message. For anyone else
    # only events, ids and counts are logged. 0 (unset) - nobody.
    owner_user_id: int = 0

    openai_api_key: str = ""
    # Strong model, not nano - plan 3.2: nano-tier models don't hold up on
    # Finnish morphology and give a useless error breakdown.
    openai_text_model: str = "gpt-5.6-terra"
    # The reader's 🔊 (word and card example): a button the user is waiting
    # on - past this, failing fast beats waiting.
    openai_tts_timeout_seconds: float = 15.0
    openai_timeout_seconds: float = 60.0

    # Plan 3.8 point 3: the in-process circuit breaker. More calls than this
    # within the window always means a bug (a human can't drive it by hand),
    # so it trips. The window is rolling: calls go through again once the
    # old ones age out of it - it caps the rate, not the total.
    breaker_max_calls: int = 60
    breaker_window_minutes: int = 10

    # The background book translator (translate/worker.py) has its own
    # breaker: one chapter is ~15 calls, glossary included, and must neither
    # trip the bot's breaker nor be starved by it. A chapter takes minutes,
    # so 60 calls in 10 minutes still means a retry loop, not reading.
    translate_breaker_max_calls: int = 60
    translate_breaker_window_minutes: int = 10
    # The total the rate window can't cap: rolling 24 hours, ~10 chapters.
    # Past it every chapter fails with "try tomorrow" until calls age out.
    translate_daily_max_calls: int = 150
    # Each SDK retry of a timed-out 300 s request may be billed, and the
    # breaker sees only one check for all of them - fewer than the bot's 3.
    translate_max_retries: int = 1
    # A 6k-char block comes back as ~6k chars of Finnish - minutes, not the
    # 60 s a reply in the chat gets.
    translate_timeout_seconds: float = 300.0

    # Photos of Finnish text (ocr.py, П11 Т3): one call per page. Empty
    # model - openai_text_model (gpt-5.6-terra takes images, checked
    # 10.12.2026). Own breaker: the bot's window, and a daily cap in
    # pages (retries count too - each is paid), ~$0.015 a page.
    openai_ocr_model: str = ""
    ocr_daily_max_pages: int = 60
    # A page is read in tens of seconds; the SDK itself never retries
    # (ocr.py retries once, under the breaker).
    ocr_timeout_seconds: float = 120.0
    # An image sent as a file; a photo is never this big.
    ocr_max_image_bytes: int = 10_000_000

    # The reader (word lookup, TTS) has its own breaker too (plan
    # 2026-11-20-kirjakaveri-reader, И6): a learner easily taps 60 words in
    # 10 minutes at reading pace, and that must not starve the bot's own
    # calls. 150 in 10 minutes is still faster than anyone reads.
    reader_breaker_max_calls: int = 150
    reader_breaker_window_minutes: int = 10
    # The total the reader's rate window can't cap (lookup and TTS cache
    # misses together, rolling 24 hours) - like translate_daily_max_calls.
    reader_daily_max_calls: int = 400
    # mp3 of tapped words (reader/speech.py), one file per word, model,
    # voice and speed. Relative to the working directory (the repo root
    # under deploy/kielikaveri.service); git-ignored.
    reader_tts_cache_dir: str = "data/tts_cache"
    # 🔊 in the reader (a tapped word, a card's example). tts-1 and tts-1-hd
    # give empty, cut-off or garbled clips of a single word
    # (reader/speech.py); gpt-4o-mini-tts speaks it whole. 1.0 checked by ear.
    reader_tts_model: str = "gpt-4o-mini-tts"
    reader_tts_speed: float = 1.0
    # Telegram lets bots download up to 20 MB; a long novel is ~1-2 MB.
    max_book_bytes: int = 5_000_000
    # An .epub/.fb2/.fb2.zip may carry pictures: up to Telegram's download
    # cap. Unpacked, translate/ebook.py caps it again (MAX_UNPACKED_BYTES).
    max_ebook_bytes: int = 20_000_000

    # The reader Mini App (plan 2026-11-20-kirjakaveri-reader, "П2"). The
    # aiohttp app listens on localhost only; Caddy in front of it holds the
    # HTTPS certificate. READER_URL is the public https address the menu
    # button opens - empty leaves Telegram's default menu button.
    reader_url: str = ""
    reader_host: str = "127.0.0.1"
    reader_port: int = 8080
    # Telegram signs initData once, when the Mini App opens. Older than this
    # is refused - a day covers a long reading session.
    reader_init_data_max_age_hours: int = 24

    database_url: str = "sqlite+aiosqlite:///./kielikaveri.db"

    log_level: str = "INFO"
    # Relative to the process's working directory (deploy/kielikaveri.service
    # sets that to the repo root) - rotated daily, 14 days kept. Empty
    # disables the file handler and logs to stdout only.
    log_file: str = "logs/kielikaveri.log"

    # Hour (0-23, Europe/Helsinki) a new study day starts for `due`
    # scheduling and the daily new-card limit - see srs/queue.py.
    day_boundary_hour: int = 4

    # Learning session shape (the reader's 📚).
    session_max_cards: int = 20
    session_max_minutes: int = 10
    # Defensive cap: never-reviewed cards of any type admitted per study day.
    daily_new_limit: int = 10
    # How many *grammar forms* the curriculum may open per study day. Kept
    # separate from daily_new_limit on purpose - a new word and a new case
    # are different units of work, and one noun has a dozen forms waiting
    # (see srs/curriculum.py).
    daily_new_forms: int = 4

    # Above this many overdue cards, learning offers to postpone the backlog
    # instead of dumping it all into one session.
    debt_threshold: int = 100
    debt_postpone_days: int = 7

    @field_validator("owner_user_id", mode="before")
    @classmethod
    def _empty_owner_is_nobody(cls, value: object) -> object:
        # .env.example ships "OWNER_USER_ID=" empty: that is "nobody", not
        # a reason for the bot to refuse to start.
        return 0 if isinstance(value, str) and not value.strip() else value

    @property
    def whitelist(self) -> set[int]:
        return {int(user_id) for user_id in self.whitelist_user_ids.split(",") if user_id.strip()}


def load_settings() -> Settings:
    return Settings()
