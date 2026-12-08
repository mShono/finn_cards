// The reader Mini App (plan 2026-11-20-kirjakaveri-reader, "П2"-"П9"):
// the list of books and chapters, one chapter as paragraphs of word spans, a
// bottom popup with the tapped word's lookup, 🔊 and ➕, phrases picked by a
// long press and a drag (or two taps), the learning screens (flashcards
// rated by buttons) and the decks (lists, search, a word's card with its
// edits). П10: a phrase's word-by-word breakdown and the better pick (💡),
// a tap outside an open field cancels it, 📋 copies. П11: the texts tab
// (folders, texts and books, a new text, a text's edit screen) instead of
// the list of books; a Finnish text's popup shows the sentence's translation.
// No build step. Book and card text is only ever set through textContent.
"use strict";

const tg = window.Telegram && window.Telegram.WebApp;
const app = document.getElementById("app");

// What a chapter that can't be read yet says instead (plan, "Старт П2").
const STATUS_TEXT = {
  queued: "переводится",
  translating: "переводится",
  failed: "не переведена",
  pending: "появится, когда дочитаешь предыдущую",
};
const OPEN_FROM_BOT = "Открой читалку кнопкой «📖 Читать» в боте.";
const TRY_AGAIN = "Не получилось, попробуй ещё раз.";

class ApiError extends Error {
  constructor(status, body) {
    super(`HTTP ${status}`);
    this.status = status;
    // The JSON body's reason, if any: a 503 from the reader's breaker says
    // "rate" or "daily", a 422 from /api/cards may say "save_failed", a 409
    // from /api/learn "stale", "session_gone" or "nothing_to_undo".
    this.reason = (body && body.reason) || null;
    // The whole JSON body: a 409 "stale" carries the session's current state.
    this.body = body || null;
  }
}

// Every API call goes through here: initData rides in the Authorization
// header (the server checks it). With a body the call is a JSON POST unless
// method says otherwise (PATCH, DELETE: the decks, П6).
async function request(path, { method, body, signal } = {}) {
  const options = {
    method: method || (body !== undefined ? "POST" : "GET"),
    headers: { Authorization: "tma " + (tg ? tg.initData : "") },
    signal,
  };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  if (!response.ok) {
    let body = null;
    try {
      body = await response.json();
    } catch (_) {
      // No JSON body (aiohttp's own 401/404 pages): only the status counts.
    }
    throw new ApiError(response.status, body && typeof body === "object" ? body : null);
  }
  return response;
}

async function api(path, options) {
  return (await request(path, options)).json();
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "onclick") node.addEventListener("click", value);
    else node.setAttribute(key, value);
  }
  for (const child of children) {
    if (child != null) node.append(child);
  }
  return node;
}

// The flashcard on screen (П5), or null: show() drops it, so keys and late
// answers can tell a card that is gone.
let cardView = null;

function show(...nodes) {
  cardView = null;
  app.replaceChildren(...nodes);
  window.scrollTo(0, 0);
}

function showError(error) {
  const text =
    error instanceof ApiError && error.status === 401
      ? OPEN_FROM_BOT
      : "Не получилось загрузить. Попробуй ещё раз.";
  show(el("p", { class: "muted" }, text));
}

function chapterSubtitle(chapter) {
  return [chapter.part, chapter.title].filter(Boolean).join(" · ");
}

// What the BackButton does when no popup is open.
let pageBack = null;
// The in-place field that is open (П10, 10.7): {editor, cancel}, or null.
// A tap outside it and the BackButton are its "Отмена" (cancelOpenEdit).
let openEdit = null;

function setBack(handler) {
  if (!tg) return;
  tg.BackButton.offClick(setBack.current || (() => {}));
  // An open field takes the BackButton first: it closes, the screen stays.
  setBack.current = handler
    ? () => {
      if (!cancelOpenEdit()) handler();
    }
    : null;
  if (handler) {
    tg.BackButton.onClick(setBack.current);
    tg.BackButton.show();
  } else {
    tg.BackButton.hide();
  }
}

function setPageBack(handler) {
  pageBack = handler;
  setBack(handler);
}

// Bumped by every move to another screen. A request remembers the value it
// started under and drops its answer if the user has moved on since.
let navigation = 0;

function navigate(back) {
  closePopup();
  openEdit = null;
  navigation += 1;
  setPageBack(back);
  return navigation;
}

// "📄 Тексты | 📚 Учить | 🗂 Колоды" on top of the three root screens.
function switcher(active) {
  const tab = (name, label, go) =>
    el(
      "button",
      {
        type: "button",
        class: name === active ? "tab active" : "tab",
        "aria-pressed": String(name === active),
        onclick: () => {
          // 📚 Учить after "📚 Учить эту колоду" (or the folder's) is
          // active but leads to the usual start (the deck choice) too.
          if (name !== active || (name === "learn" && (learn.fromDeck || learn.fromFolder))) go();
        },
      },
      label,
    );
  return el(
    "nav",
    { class: "switch" },
    tab("texts", "📄 Тексты", showTexts),
    tab("learn", "📚 Учить", showLearn),
    tab("decks", "🗂 Колоды", showDeckList),
  );
}

// --- texts and folders (П11, Т1) ------------------------------------------------
// Screens: the folders ("📥 Входящие" first) -> a folder (its texts and
// books; a book unfolds into its chapters) -> a text (its first chapter, the
// reader as for a book). "➕ Новый текст" and "✍️ Править текст" are screens
// of their own with one textarea. "Текст" in the API is any book record:
// kind "text" (pasted or sent, Finnish) or "book" (translated). Nothing is
// cached: every screen asks the server again.

const FOLDER_NAME_MAX = 64;
const TEXT_TITLE_MAX = 128;
const TEXT_MAX_CHARS = 100000;
const FOLDER_NAME_TEXT = `Название папки - от 1 до ${FOLDER_NAME_MAX} символов.`;
const TEXT_TITLE_TEXT = `Название - от 1 до ${TEXT_TITLE_MAX} символов.`;
const FOLDER_GONE_TEXT = "Папка уже удалена.";
const TEXT_GONE_TEXT = "Текст уже удалён.";
const TEXT_EMPTY_TEXT = "В тексте нет ни одного слова.";
const TEXT_TOO_LONG_TEXT = "Текст слишком длинный: до 100 000 знаков. Раздели его на части.";
const TEXT_DUPLICATE_TEXT = "Этот текст уже сохранён.";
const LEAVE_UNSAVED_TEXT = "Уйти без сохранения? Правка пропадёт.";
const NO_FOLDER_DECK_TEXT = "В колоде папки пока нет карточек: нажми ➕ на слове в тексте.";

function textCount(n) {
  return `${n} ${plural(n, "текст", "текста", "текстов")}`;
}

// The folder a text lives in, or the folder list when it is not known.
function folderBack(folderId) {
  return folderId ? () => showFolder(folderId) : showTexts;
}

// Errors of the texts' and folders' requests, by the contract's reasons.
function textsErrorText(error, gone = TEXT_GONE_TEXT) {
  if (isNotFound(error)) return gone;
  if (error instanceof ApiError && error.status === 413) return TEXT_TOO_LONG_TEXT;
  if (error instanceof ApiError && error.status === 422) {
    if (error.reason === "empty") return TEXT_EMPTY_TEXT;
    if (error.reason === "too_long") return TEXT_TOO_LONG_TEXT;
  }
  if (isConflict(error, "not_text")) return "Книгу здесь не поправить: править можно только тексты.";
  if (isConflict(error, "translating")) {
    return "Книга сейчас переводится: удалить её можно, когда перевод закончится.";
  }
  return errorText(error);
}

function folderErrorText(error, name) {
  if (error instanceof ApiError && error.status === 422) return FOLDER_NAME_TEXT;
  if (isConflict(error, "duplicate_name")) return `Папка «${name}» уже есть.`;
  if (isConflict(error, "inbox")) return "«Входящие» не переименовать и не удалить.";
  return textsErrorText(error, FOLDER_GONE_TEXT);
}

// --- the folder list ----------------------------------------------------------

async function showTexts() {
  const view = navigate(null);
  show(switcher("texts"), loading());
  let data;
  try {
    data = await api("api/folders");
  } catch (error) {
    if (view === navigation) show(switcher("texts"), el("p", { class: "muted" }, errorText(error)));
    return;
  }
  if (view !== navigation) return;
  const folders = data.folders || [];
  const list = el("ul", { class: "chapters folders" });
  for (const folder of folders) {
    list.append(el("li", { class: "ready", onclick: () => showFolder(folder.id) },
      el("span", {}, folder.name),
      el("span", { class: "status" }, textCount(folder.texts))));
  }
  const inbox = folders.find((folder) => folder.is_inbox);
  const create = el("button", { type: "button", class: "new-text" }, "➕ Новый текст");
  create.addEventListener("click", () => showNewText(inbox ? inbox.id : null, showTexts));
  show(switcher("texts"), create, list, newFolderBlock(view),
    el("p", { class: "muted small hint-below" }, "Финский текст можно вставить сюда или прислать боту."));
}

// "➕ Новая папка": the name is typed right under the list.
function newFolderBlock(view) {
  const block = el("div", { class: "new-deck" });
  const open = el("button", { type: "button", class: "secondary" }, "➕ Новая папка");
  open.addEventListener("click", () => {
    const editor = inlineEditor(makeGuard(), {
      placeholder: "Название папки",
      maxLength: FOLDER_NAME_MAX,
      label: "Создать",
      onCancel: () => block.replaceChildren(open),
      onSubmit: (name, ed) => {
        if (!name) {
          ed.error.textContent = FOLDER_NAME_TEXT;
          return;
        }
        submitEdit(ed, view, () => api("api/folders", { body: { name } }), () => showTexts(),
          (error) => folderErrorText(error, name));
      },
    });
    block.replaceChildren(editor.node);
    editor.input.focus();
  });
  block.append(open);
  return block;
}

// --- one folder ---------------------------------------------------------------

async function showFolder(folderId) {
  const view = navigate(showTexts);
  show(loading());
  let data;
  try {
    data = await api(`api/folders/${encodeURIComponent(folderId)}/texts`);
  } catch (error) {
    if (view === navigation) showNotice(isNotFound(error) ? FOLDER_GONE_TEXT : errorText(error), showTexts);
    return;
  }
  if (view === navigation) renderFolder(view, data.folder, data.texts || []);
}

function renderFolder(view, folder, texts) {
  const guard = makeGuard();
  const reopen = () => showFolder(folder.id);
  const errorNode = el("p", { class: "error small" });
  const editArea = el("div", {});

  // "📚 Учить колоду папки": the folder's deck exists after the first ➕.
  const learnButton = guardButton(guard, el("button", { type: "button" }, "📚 Учить колоду папки"));
  learnButton.addEventListener("click", () => learnFolder(folder));
  const head = [learnButton];
  const menu = el("div", { class: "menu", hidden: "" });
  if (!folder.is_inbox) {
    const rename = guardButton(guard, el("button", { type: "button", class: "secondary" }, "✍️ Переименовать"));
    const remove = guardButton(guard, el("button", { type: "button", class: "secondary danger" },
      "🗑 Удалить папку"));
    rename.addEventListener("click", () => {
      menu.hidden = true;
      const editor = inlineEditor(guard, {
        value: folder.name,
        placeholder: "Название папки",
        maxLength: FOLDER_NAME_MAX,
        onCancel: () => editArea.replaceChildren(),
        onSubmit: (name, ed) => {
          if (!name) {
            ed.error.textContent = FOLDER_NAME_TEXT;
            return;
          }
          submitEdit(ed, view,
            () => api(`api/folders/${encodeURIComponent(folder.id)}`, { method: "PATCH", body: { name } }),
            reopen, (error) => folderErrorText(error, name));
        },
      });
      editArea.replaceChildren(editor.node);
      editor.input.focus();
    });
    remove.addEventListener("click", () => {
      menu.hidden = true;
      deleteFolder(view, folder, guard, errorNode);
    });
    menu.append(rename, remove);
  }
  if (menu.childElementCount) {
    const menuButton = guardButton(guard, el("button", { type: "button", class: "secondary menu-button",
      "aria-label": "Ещё", "aria-expanded": "false" }, "⋯"));
    menuButton.addEventListener("click", () => {
      menu.hidden = !menu.hidden;
      menuButton.setAttribute("aria-expanded", String(!menu.hidden));
    });
    head.push(menuButton);
  }
  const nodes = [
    el("h1", {}, folder.name),
    el("p", { class: "muted small counters" }, textCount(folder.texts)),
    el("div", { class: "deck-head" }, ...head),
  ];
  if (!folder.deck_id) {
    learnButton.disabled = true;
    // Not in the guard: it stays disabled while a request runs and after.
    guard.buttons.splice(guard.buttons.indexOf(learnButton), 1);
    nodes.push(el("p", { class: "muted small" }, NO_FOLDER_DECK_TEXT));
  }
  const create = guardButton(guard, el("button", { type: "button", class: "secondary new-text" },
    "➕ Новый текст"));
  create.addEventListener("click", () => showNewText(folder.id, reopen));
  nodes.push(menu, editArea, errorNode, create);
  const list = el("ul", { class: "texts" });
  const menus = { open: null };
  for (const text of texts) list.append(textItem(view, folder, text, guard, menus, errorNode));
  nodes.push(texts.length ? list : el("p", { class: "muted" }, "Здесь пока пусто."));
  show(...nodes);
}

function learnFolder(folder) {
  if (!folder.deck_id) return;
  learn.decks = [];
  learn.deckId = folder.deck_id;
  learn.fromDeck = null;
  learn.fromFolder = folder.id;
  showSides();
}

function deleteFolder(view, folder, guard, errorNode) {
  if (guard.busy) return;
  const what = folder.texts
    ? `Тексты из неё (${folder.texts}) уйдут во «Входящие»`
    : "Текстов в ней нет";
  askConfirm(`Удалить папку «${folder.name}»? ${what}, колода папки останется со всеми карточками.`, () => {
    if (guard.busy || view !== navigation) return;
    setGuard(guard, true);
    errorNode.textContent = "";
    request(`api/folders/${encodeURIComponent(folder.id)}`, { method: "DELETE" })
      .then(() => {
        if (view === navigation) showTexts();
      })
      .catch((error) => {
        if (view !== navigation) return;
        // Deleted already (another tap, another tab): the list shows that.
        if (isNotFound(error)) {
          showTexts();
          return;
        }
        setGuard(guard, false);
        errorNode.textContent = folderErrorText(error, folder.name);
      });
  });
}

// "Глава 3 · Часть первая · Название": a book's chapter line in the folder.
function chapterLine(chapter, back) {
  const ready = chapter.status === "done";
  return el(
    "li",
    ready ? { class: "ready", onclick: () => showChapter(chapter.id, back) } : {},
    el("span", {}, `Глава ${chapter.number}`, el("br"),
      el("span", { class: "muted small" }, chapterSubtitle(chapter))),
    el("span", { class: "status" }, ready ? "" : STATUS_TEXT[chapter.status] || ""),
  );
}

function textCaption(text) {
  if (text.kind === "book") {
    const n = (text.chapters || []).length;
    return `📖 книга · ${n} ${plural(n, "глава", "главы", "глав")}`;
  }
  const created = text.created_at ? new Date(text.created_at) : null;
  return created && !Number.isNaN(created.getTime()) ? `📄 ${shortDate(created, new Date())}` : "📄";
}

// One text of the folder: a tap opens it (a book unfolds into its
// chapters), ⋯ its menu. One menu open at a time (menus.open closes it).
function textItem(view, folder, text, guard, menus, errorNode) {
  const back = () => showFolder(folder.id);
  const chapters = el("ul", { class: "chapters book-chapters", hidden: "" });
  if (text.kind === "book") {
    for (const chapter of text.chapters || []) chapters.append(chapterLine(chapter, back));
  }
  const area = el("div", { class: "text-area" });
  const menu = el("div", { class: "menu", hidden: "" });
  const closeMenu = () => {
    menu.hidden = true;
    if (menus.open === closeMenu) menus.open = null;
  };
  const openText = () => {
    if (guard.busy) return;
    if (text.kind === "book") {
      chapters.hidden = !chapters.hidden;
      return;
    }
    const first = (text.chapters || [])[0];
    if (first) showChapter(first.id, back);
  };
  const action = (label, onTap, cls = "secondary") => {
    const button = guardButton(guard, el("button", { type: "button", class: cls }, label));
    button.addEventListener("click", () => {
      if (guard.busy) return;
      closeMenu();
      onTap();
    });
    return button;
  };
  menu.append(
    action(text.kind === "book" ? "📖 Главы" : "📖 Открыть", openText),
    action("✍️ Переименовать", () => renameText(view, text, guard, area, back)),
    action("📂 Перенести в папку", () => pickTargetFolder(view, text, guard, area, errorNode, back)),
  );
  if (text.kind === "text") {
    menu.append(action("✍️ Править текст", () => showTextEdit(text.id, back)));
  }
  menu.append(action("🗑 Удалить", () => deleteText(view, text, guard, errorNode, back), "secondary danger"));

  const menuButton = guardButton(guard, el("button", { type: "button", class: "secondary menu-button",
    "aria-label": "Действия с текстом" }, "⋯"));
  menuButton.addEventListener("click", (event) => {
    event.stopPropagation();
    if (!menu.hidden) {
      closeMenu();
      return;
    }
    if (menus.open) menus.open();
    menu.hidden = false;
    menus.open = closeMenu;
  });
  const row = el("div", { class: "text-row ready" },
    el("span", { class: "text-title" }, text.title, el("br"),
      el("span", { class: "muted small" }, textCaption(text))),
    menuButton);
  row.addEventListener("click", openText);
  return el("li", {}, row, menu, area, chapters);
}

function renameText(view, text, guard, area, back) {
  const editor = inlineEditor(guard, {
    value: text.title,
    placeholder: "Название текста",
    maxLength: TEXT_TITLE_MAX,
    onCancel: () => area.replaceChildren(),
    onSubmit: (title, ed) => {
      if (!title) {
        ed.error.textContent = TEXT_TITLE_TEXT;
        return;
      }
      if (title === text.title) {
        area.replaceChildren();
        if (openEdit && openEdit.editor === ed) openEdit = null;
        return;
      }
      submitEdit(ed, view,
        () => api(`api/texts/${encodeURIComponent(text.id)}`, { method: "PATCH", body: { title } }),
        back, (error) => (error instanceof ApiError && error.status === 422 ? TEXT_TITLE_TEXT
          : textsErrorText(error)));
    },
  });
  area.replaceChildren(editor.node);
  editor.input.focus();
}

// "📂 Перенести в папку": the folders as buttons, this text's own marked.
function pickTargetFolder(view, text, guard, area, errorNode, back) {
  setGuard(guard, true);
  errorNode.textContent = "";
  area.replaceChildren(loading());
  api("api/folders")
    .then((data) => {
      if (view !== navigation) return;
      setGuard(guard, false);
      const buttons = (data.folders || []).map((folder) => {
        const here = folder.id === text.folder_id;
        const button = el("button", { type: "button", class: "secondary" },
          here ? `${folder.name} (сейчас здесь)` : folder.name);
        if (here) button.disabled = true;
        else guardButton(guard, button);
        button.addEventListener("click", () => moveText(view, text, folder, guard, errorNode, back));
        return button;
      });
      const cancel = guardButton(guard, el("button", { type: "button", class: "secondary" }, "Отмена"));
      cancel.addEventListener("click", () => {
        if (!guard.busy) area.replaceChildren();
      });
      area.replaceChildren(el("h2", {}, "В какую папку?"), el("div", { class: "choices" }, ...buttons, cancel));
    })
    .catch((error) => {
      if (view !== navigation) return;
      setGuard(guard, false);
      area.replaceChildren();
      errorNode.textContent = errorText(error);
    });
}

function moveText(view, text, folder, guard, errorNode, back) {
  if (guard.busy) return;
  setGuard(guard, true);
  errorNode.textContent = "";
  api(`api/texts/${encodeURIComponent(text.id)}`, { method: "PATCH", body: { folder_id: folder.id } })
    .then(() => {
      if (view === navigation) back();
    })
    .catch((error) => {
      if (view !== navigation) return;
      setGuard(guard, false);
      errorNode.textContent = isNotFound(error) ? "Текст или папка уже удалены." : textsErrorText(error);
    });
}

function deleteText(view, text, guard, errorNode, back) {
  if (guard.busy) return;
  const what = text.kind === "book" ? "книгу" : "текст";
  askConfirm(`Удалить ${what} «${text.title}»? Карточки из него останутся в колодах.`, () => {
    if (guard.busy || view !== navigation) return;
    setGuard(guard, true);
    errorNode.textContent = "";
    request(`api/texts/${encodeURIComponent(text.id)}`, { method: "DELETE" })
      .then(() => {
        if (view === navigation) back();
      })
      .catch((error) => {
        if (view !== navigation) return;
        // Deleted already: the folder shows that.
        if (isNotFound(error)) {
          back();
          return;
        }
        setGuard(guard, false);
        errorNode.textContent = textsErrorText(error);
      });
  });
}

// ?screen=text&id=...: the text's first chapter, back to its folder.
async function openTextById(textId) {
  const view = navigate(showTexts);
  show(loading());
  let data;
  try {
    data = await api(`api/texts/${encodeURIComponent(textId)}`);
  } catch (error) {
    if (view === navigation) showNotice(isNotFound(error) ? TEXT_GONE_TEXT : errorText(error), showTexts);
    return;
  }
  if (view !== navigation) return;
  const text = data.text;
  const first = (text.chapters || [])[0];
  // A book whose first chapter is not translated yet: its folder.
  if (!first || first.status !== "done") showFolder(text.folder_id);
  else showChapter(first.id, folderBack(text.folder_id));
}

// --- a text typed or pasted in, or edited -------------------------------------

// The textarea screens' BackButton and "Отмена": with changes, ask first.
function leaveEditor(dirty, back) {
  if (dirty()) askConfirm(LEAVE_UNSAVED_TEXT, back);
  else back();
}

// The textarea's paragraphs: one per line, the empty ones dropped (the
// server drops them too).
function textareaParagraphs(value) {
  return value.split("\n").map((line) => line.trim()).filter(Boolean);
}

// A check before the request; the server checks again.
// The length counted as the server does (texts_core.check_paragraphs): the
// non-empty paragraphs' lengths summed, the line breaks not counted, in code
// points as Python counts.
function textInputError(value) {
  const paragraphs = textareaParagraphs(value.replace(/\r\n?/g, "\n"));
  if (paragraphs.length === 0) return TEXT_EMPTY_TEXT;
  const length = paragraphs.reduce((sum, paragraph) => sum + Array.from(paragraph).length, 0);
  if (length > TEXT_MAX_CHARS) return TEXT_TOO_LONG_TEXT;
  return "";
}

// "➕ Новый текст": into folderId (null: the inbox). Saved, it opens; a
// text saved before opens too, with a note.
function showNewText(folderId, back) {
  const area = el("textarea", { class: "text-input", lang: "fi", rows: "12",
    placeholder: "Вставь финский текст. Абзацы - с новой строки.", "aria-label": "Текст" });
  const dirty = () => area.value.trim() !== "";
  const view = navigate(() => leaveEditor(dirty, back));
  const guard = makeGuard();
  const save = guardButton(guard, el("button", { type: "button" }, "Сохранить"));
  const cancel = guardButton(guard, el("button", { type: "button", class: "secondary" }, "Отмена"));
  const status = el("p", { class: "muted small" });
  const error = el("p", { class: "error small" });
  cancel.addEventListener("click", () => {
    if (!guard.busy) leaveEditor(dirty, back);
  });
  save.addEventListener("click", () => {
    if (guard.busy) return;
    const problem = textInputError(area.value);
    error.textContent = problem;
    if (problem) return;
    setGuard(guard, true);
    area.readOnly = true;
    save.textContent = "…";
    status.textContent = "Сохраняю и придумываю название…";
    api("api/texts", { body: { text: area.value, folder_id: folderId } })
      .then((data) => {
        if (view !== navigation) return;
        const text = data.text;
        const first = (text.chapters || [])[0];
        if (!first) {
          showFolder(text.folder_id);
          return;
        }
        showChapter(first.id, folderBack(text.folder_id), data.duplicate ? TEXT_DUPLICATE_TEXT : "");
      })
      .catch((err) => {
        if (view !== navigation) return;
        setGuard(guard, false);
        area.readOnly = false;
        save.textContent = "Сохранить";
        status.textContent = "";
        error.textContent = textsErrorText(err, FOLDER_GONE_TEXT);
      });
  });
  show(
    el("h1", {}, "Новый текст"),
    el("p", { class: "muted small" }, "Финский текст: по словам можно будет тапать, как в книге."),
    area,
    el("div", { class: "pair" }, save, cancel),
    status,
    error,
  );
  area.focus();
}

// "✍️ Править текст": the text's paragraphs in one textarea, a blank line
// between them. Saved, the text opens again; back: where "Отмена" goes.
async function showTextEdit(textId, back) {
  let dirty = () => false;
  const view = navigate(() => leaveEditor(dirty, back));
  show(loading());
  let data;
  try {
    data = await api(`api/texts/${encodeURIComponent(textId)}/paragraphs`);
  } catch (error) {
    if (view === navigation) showNotice(textsErrorText(error), back);
    return;
  }
  if (view !== navigation) return;
  const original = data.paragraphs.join("\n\n");
  const area = el("textarea", { class: "text-input", lang: "fi", rows: "16", "aria-label": "Текст" });
  area.value = original;
  dirty = () => area.value !== original;
  const guard = makeGuard();
  const save = guardButton(guard, el("button", { type: "button" }, "Сохранить"));
  const cancel = guardButton(guard, el("button", { type: "button", class: "secondary" }, "Отмена"));
  const error = el("p", { class: "error small" });
  cancel.addEventListener("click", () => {
    if (!guard.busy) leaveEditor(dirty, back);
  });
  save.addEventListener("click", () => {
    if (guard.busy) return;
    if (!dirty()) {
      back();
      return;
    }
    const problem = textInputError(area.value);
    error.textContent = problem;
    if (problem) return;
    setGuard(guard, true);
    area.readOnly = true;
    save.textContent = "…";
    api(`api/texts/${encodeURIComponent(textId)}/paragraphs`,
      { method: "PUT", body: { paragraphs: textareaParagraphs(area.value) } })
      .then((answer) => {
        if (view !== navigation) return;
        const text = answer.text;
        const first = (text.chapters || [])[0];
        if (first) showChapter(first.id, folderBack(text.folder_id));
        else showFolder(text.folder_id);
      })
      .catch((err) => {
        if (view !== navigation) return;
        setGuard(guard, false);
        area.readOnly = false;
        save.textContent = "Сохранить";
        error.textContent = textsErrorText(err);
      });
  });
  show(
    el("p", { class: "muted small" }, data.title),
    el("h1", {}, "Править текст"),
    el("p", { class: "muted small" },
      "Абзацы - через пустую строку. Карточки, которые уже добавлены, не изменятся."),
    area,
    el("div", { class: "pair" }, save, cancel),
    error,
  );
}

// --- one chapter --------------------------------------------------------------

function paragraph(pieces, index) {
  // [gap, word, gap, word, ..., gap] from the server (fst_check.split_words):
  // words at odd indices. data-i is the word's index in
  // fst_check.words(paragraph), data-p the paragraph's index in the chapter:
  // together they are the address /api/lookup takes.
  const p = el("p", { "data-p": String(index) });
  pieces.forEach((piece, i) => {
    if (i % 2 === 1) p.append(el("span", { class: "w", "data-i": String((i - 1) / 2) }, piece));
    else if (piece) p.append(piece);
  });
  paragraphPieces.set(p, pieces);
  return p;
}

// Each chapter paragraph's pieces, for its sentences' text (📋, П10).
const paragraphPieces = new WeakMap();

// The Finnish sentence word `index` of paragraph p stands in, as in the
// text: from its first word to its last, with an opening quote before and
// the punctuation after (the sentence cut is sentenceIds'). "" if unknown.
function sentenceText(p, index) {
  const pieces = paragraphPieces.get(p);
  if (!pieces) return "";
  const ids = sentenceIds(pieces);
  const id = ids[index];
  if (id === undefined) return "";
  const first = ids.indexOf(id);
  const last = ids.lastIndexOf(id);
  const before = (pieces[2 * first] || "").match(/[«„“"'([]*$/)[0];
  const after = (pieces[2 * last + 2] || "").match(/^\S*/)[0];
  return before + pieces.slice(2 * first + 1, 2 * last + 2).join("") + after;
}

// label: "Глава" in a book, "Часть" in a long text (П11).
function nextBlock(next, label = "Глава") {
  if (next == null) return el("p", { class: "muted next" }, "Это последняя глава.");
  if (next.status === "done") {
    return el(
      "div",
      { class: "next" },
      el("button", { onclick: () => showChapter(next.id) }, `${label} ${next.number} →`),
    );
  }
  return el(
    "p",
    { class: "muted next" },
    `Глава ${next.number}: ${STATUS_TEXT[next.status] || ""}. Бот напишет, когда она будет готова.`,
  );
}

function textBlock(chapter) {
  const text = el("div", { class: "text", lang: "fi" }, ...chapter.paragraphs.map(paragraph));
  // Each paragraph's words by sentence: a phrase stays inside one (П9).
  const sentences = chapter.paragraphs.map(sentenceIds);
  // A released drag opens the phrase through openPhrase, as the two-tap
  // fallback and the popup's 💡 do (П10): one way to mark and ask.
  const gesture = phraseGesture(text, sentences,
    (p, start, end) => openPhrase(chapter.id, p, start, end),
    (span) => openWord(chapter.id, span));
  text.addEventListener("click", (event) => {
    // The click a long press sends on release is not a tap.
    if (gesture.swallowsClick()) {
      event.stopPropagation();
      return;
    }
    const word = event.target.closest("span.w");
    if (!word) return;
    if (phrasePick) pickPhraseEnd(chapter.id, sentences, word);
    else openWord(chapter.id, word);
  });
  return text;
}

// The source language of the chapter on screen: "fi" for a Finnish text
// (П11), whose popup's sentence_ru is the sentence's translation, not the
// original.
let chapterLang = null;

// back: where the BackButton goes - the chapter's deck (П6), a word, or
// (null) the folder the text lives in (П11). notice: a line over the text
// ("Этот текст уже сохранён.").
async function showChapter(chapterId, back = null, notice = "") {
  const view = navigate(back);
  let chapter;
  try {
    chapter = await api(`api/chapters/${encodeURIComponent(chapterId)}`);
  } catch (error) {
    if (view === navigation) showError(error);
    return;
  }
  if (view !== navigation) return;
  const book = chapter.book;
  if (!back) setPageBack(folderBack(book.folder_id));
  chapterLang = book.source_lang || null;
  const nodes = [];
  if (notice) nodes.push(el("div", { class: "banner notice" }, notice));
  if (book.kind === "text") {
    // A text is one chapter unless it is long: its parts are numbered.
    nodes.push(el("h1", {}, book.title));
    if (chapter.number > 1 || chapter.next) {
      nodes.push(el("p", { class: "muted small" }, `Часть ${chapter.number}`));
    }
  } else {
    nodes.push(
      el("p", { class: "muted small" }, book.title),
      el("h1", {}, `Глава ${chapter.number}`),
      el("p", { class: "muted small" }, chapterSubtitle(chapter)),
    );
  }
  if (book.source_lang !== "fi") {
    nodes.push(el("div", { class: "banner" }, "Машинный перевод: изредка в нём бывают смысловые ошибки."));
  }
  nodes.push(textBlock(chapter));
  if (book.kind === "text") {
    if (chapter.next) nodes.push(nextBlock(chapter.next, "Часть"));
    // Back from the edit screen (or after its save) is this text again.
    const edit = el("button", { type: "button", class: "secondary edit-text-button" }, "✍️ Править текст");
    edit.addEventListener("click", () => showTextEdit(book.id, () => showChapter(chapter.id, back)));
    nodes.push(edit);
  } else {
    nodes.push(nextBlock(chapter.next));
  }
  show(...nodes);
}

// --- word popup (П3) ----------------------------------------------------------

const popup = el("div", { class: "popup", role: "dialog", hidden: "" });
document.body.append(popup);

// The word (or phrase, П9) the popup is about: {key, span, spans,
// controller, looked}. key is null after a failed lookup, so tapping the same
// word again retries. looked is set once the lookup has answered or failed: a
// later /api/lemma is then ignored. The controller aborts both the lemma and
// the lookup request. spans are the highlighted words, span the one kept
// above the popup.
let current = null;
let audioController = null;

function wordAddress(chapterId, span) {
  return {
    chapter_id: chapterId,
    paragraph: Number(span.closest("p").dataset.p),
    token: Number(span.dataset.i),
  };
}

function errorText(error) {
  if (error instanceof ApiError && error.status === 401) return OPEN_FROM_BOT;
  if (isConflict(error, "session_gone")) return SESSION_GONE_TEXT;
  // TTS without an OpenAI key: no sound, everything else works.
  if (error instanceof ApiError && error.status === 503 && error.reason === "no_openai") {
    return "Озвучка сейчас недоступна.";
  }
  if (error instanceof ApiError && error.status === 503) {
    return error.reason === "daily"
      ? "Слишком много запросов, попробуй завтра."
      : "Слишком много запросов, попробуй через несколько минут.";
  }
  if (error instanceof ApiError && error.status === 422 && error.reason === "save_failed") {
    return "Не получилось сохранить карточку.";
  }
  return TRY_AGAIN;
}

function openWord(chapterId, span) {
  const address = wordAddress(chapterId, span);
  const key = `${address.chapter_id}:${address.paragraph}:${address.token}`;
  // The same word again: its lookup is still running or already shown.
  if (current && current.key === key) return;
  // Another word: the previous lookup (and its sound) is aborted.
  closePopup();
  const mine = { key, span, spans: [span], controller: new AbortController(), looked: false };
  current = mine;
  span.classList.add("active");
  popup.replaceChildren(el("p", { class: "muted" }, "загружаю…"));
  popup.hidden = false;
  document.body.classList.add("with-popup");
  setBack(closePopup);
  keepVisible(span);
  // Both at once: the FST lemma answers in milliseconds and fills the first
  // line while the lookup (a model call, seconds) is still running.
  api("api/lemma", { body: address, signal: mine.controller.signal })
    .then((data) => {
      if (current === mine && !mine.looked) renderLemma(data);
    })
    .catch(() => {
      // Silently: the lookup shows the lemma, or its own error, anyway.
    });
  api("api/lookup", { body: address, signal: mine.controller.signal })
    .then((data) => {
      if (current !== mine) return;
      mine.looked = true;
      renderLookup(data, address);
    })
    .catch((error) => {
      if (current !== mine || error.name === "AbortError") return;
      mine.looked = true;
      mine.key = null;
      popup.replaceChildren(el("p", { class: "muted" }, errorText(error)));
    });
}

// The popup's first line before the lookup answers: the FST lemma (several
// readings joined by " / "). No lemma: the popup stays at "загружаю…".
function renderLemma(data) {
  const lemmas = [...new Set((data.lemmas || []).filter(Boolean))];
  if (lemmas.length === 0) return;
  popup.replaceChildren(
    el("p", { class: "lemma" }, el("b", { lang: "fi" }, lemmas.join(" / "))),
    el("p", { class: "muted" }, "загружаю…"),
  );
  keepVisible(current.span);
}

function renderLookup(data, address) {
  const nodes = [
    el("p", { class: "lemma" },
      el("b", { lang: "fi" }, data.lemma),
      data.pos ? el("span", { class: "muted small" }, " " + data.pos) : null),
  ];
  if (data.puhekieli) {
    nodes.push(el("p", { class: "muted small" }, "разговорное: ",
      el("span", { lang: "fi" }, data.puhekieli)));
  }
  if (data.form_ru) nodes.push(el("p", { class: "form muted" }, data.form_ru));
  nodes.push(el("p", { class: "translation" }, data.translation_ru));
  nodes.push(sentenceLine(data.sentence_ru));
  const copyStatus = el("p", { class: "muted small copy-status" });
  const p = current.span.closest("p");
  nodes.push(sentenceCopy(sentenceText(p, address.token), copyStatus));
  if (data.fst_flagged || !data.in_dictionary) {
    nodes.push(el("p", { class: "warn small" },
      "⚠️ Словарь не знает это слово: может, это имя или ошибка перевода. Проверь."));
  }
  const speak = el("button", { class: "speak", type: "button", "aria-label": "Произнести" }, "🔊");
  const speakError = el("p", { class: "muted small" });
  speak.addEventListener("click", () =>
    playSound(speak, speakError, (signal) => request("api/tts", { body: address, signal })));
  // 📋 the word as it stands in the text (П10, 10.8).
  const surface = current.span.textContent;
  const copy = copyButton(() => surface, copyStatus, "Копировать слово");
  const add = el("button", { class: "add", type: "button", "aria-label": "В колоду" }, "➕");
  const addError = el("p", { class: "muted small" });
  if (data.in_deck) markAdded(add, "duplicate");
  else add.addEventListener("click", () => addCard(() => api("api/cards", { body: address }), add, addError));
  // П9's fallback for a phone where the drag does not work: this word, then
  // a tap on the phrase's last word.
  const phrase = el("button", { class: "phrase-start secondary", type: "button" }, "⟷ Выражение");
  phrase.addEventListener("click", (event) => {
    // The button leaves the popup at once: the document's click must not
    // take it for a tap outside and close the pick.
    event.stopPropagation();
    startPhrasePick(address);
  });
  nodes.push(el("div", { class: "actions" }, speak, copy, add, phrase), speakError, copyStatus, addError);
  popup.replaceChildren(...nodes.filter(Boolean));
  keepVisible(current.span);
}

// sentence_ru under the translation: in a book the original sentence, in a
// Finnish text (П11) the sentence's Russian translation. null without one.
function sentenceLine(sentenceRu) {
  if (!sentenceRu) return null;
  const label = chapterLang === "fi" ? "перевод предложения: " : "в оригинале: ";
  return el("p", { class: "sentence muted small" }, label, sentenceRu);
}

// ➕: saves the word (or the phrase) as a card in the chapter's deck: save()
// makes the request. It is not aborted when the popup closes (the card is
// saved or it is not). Its answer only touches this button and this error
// line: they belong to the popup they were made for and are detached once
// another word is shown.
function addCard(save, button, errorNode) {
  if (button.disabled) return;
  button.disabled = true;
  button.textContent = "…";
  errorNode.textContent = "";
  save()
    .then((data) => markAdded(button, data.status))
    .catch((error) => {
      button.disabled = false;
      button.textContent = "➕";
      errorNode.textContent = errorText(error);
    });
}

function markAdded(button, status) {
  button.disabled = true;
  button.classList.add("done");
  button.textContent = status === "duplicate" ? "✓ уже в колоде" : "✓ в колоде";
}

// 🔊: the WAV comes through fetch (an <audio src> can't send Authorization)
// and plays through Web Audio. An Audio element on a blob: URL, played after
// an awaited fetch, stayed silent in Telegram (Android and web): the tap's user activation is
// gone by then. An AudioContext resumed synchronously inside the tap stays
// unlocked, so the sound may start whenever the fetch ends.
let audioContext = null;
let audioSource = null;

function unlockAudio() {
  const Context = window.AudioContext || window.webkitAudioContext;
  if (!Context) return null;
  if (!audioContext) audioContext = new Context();
  // Must run in the tap itself, before any await.
  if (audioContext.state !== "running") audioContext.resume().catch(() => {});
  return audioContext;
}

function stopSound() {
  if (audioSource) {
    try {
      audioSource.stop();
    } catch (_) {
      // Already stopped.
    }
    audioSource = null;
  }
}

function soundErrorText(error) {
  // The error's name only (NotAllowedError, EncodingError, ...): it helps to
  // tell an autoplay block from a broken file, and carries no book text.
  return error && error.name ? `Не получилось воспроизвести (${error.name}).` : TRY_AGAIN;
}

// fetchSound(signal) makes the request: the word's /api/tts in the popup,
// the card example's /api/learn/tts on a flashcard.
function playSound(button, errorNode, fetchSound) {
  if (button.disabled) return;
  const context = unlockAudio();
  if (!context) {
    errorNode.textContent = "Этот браузер не умеет воспроизводить звук.";
    return;
  }
  button.disabled = true;
  errorNode.textContent = "";
  stopSound();
  const controller = new AbortController();
  audioController = controller;
  fetchAndPlay(context, fetchSound, controller, button, errorNode);
}

async function fetchAndPlay(context, fetchSound, controller, button, errorNode) {
  let data;
  try {
    const response = await fetchSound(controller.signal);
    data = await response.arrayBuffer();
  } catch (error) {
    if (error.name !== "AbortError") errorNode.textContent = errorText(error);
    button.disabled = false;
    return;
  }
  if (controller.signal.aborted) return;
  try {
    // The callback form: older Safari has no promise-returning decodeAudioData.
    const buffer = await new Promise((resolve, reject) =>
      context.decodeAudioData(data, resolve, reject));
    if (controller.signal.aborted) return;
    // The tap's resume() may still be settling: wait for it, but at most a
    // second - when the browser refused the unlock it can stay pending forever.
    if (context.state !== "running") {
      await Promise.race([
        context.resume().catch(() => {}),
        new Promise((resolve) => setTimeout(resolve, 1000)),
      ]);
    }
    if (controller.signal.aborted) return;
    if (context.state !== "running") {
      button.disabled = false;
      errorNode.textContent = `Не получилось воспроизвести (AudioContext: ${context.state}).`;
      return;
    }
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    source.onended = () => {
      if (audioSource === source) audioSource = null;
      button.disabled = false;
    };
    audioSource = source;
    source.start();
  } catch (error) {
    button.disabled = false;
    errorNode.textContent = soundErrorText(error);
  }
}

function closePopup() {
  phrasePick = null;
  if (current) {
    current.controller.abort();
    for (const span of current.spans) span.classList.remove("active");
    current = null;
  }
  if (audioController) {
    audioController.abort();
    audioController = null;
  }
  stopSound();
  if (popup.hidden) return;
  popup.hidden = true;
  popup.replaceChildren();
  document.body.classList.remove("with-popup");
  setBack(pageBack);
}

// Scroll the tapped word above the popup when the popup covers it.
function keepVisible(span) {
  const word = span.getBoundingClientRect();
  const top = popup.getBoundingClientRect().top;
  if (word.bottom > top - 8) {
    window.scrollBy({ top: word.bottom - top + 24, behavior: "smooth" });
  }
}

// A tap outside the popup (and not on another word) closes it.
// A target already detached (a popup button that replaced the popup's
// content, e.g. "⟷ Выражение") was inside the popup too. The click a
// released long press sends (a mouse let go on another word or outside the
// text lands on a common ancestor) is not a tap either.
document.addEventListener("click", (event) => {
  if (popup.hidden) return;
  if (!event.target.isConnected || Date.now() < gestureClickUntil) return;
  if (popup.contains(event.target) || event.target.closest("span.w")) return;
  closePopup();
});

// --- phrases (П9) -------------------------------------------------------------
// 2 to 5 words in a row (4 in П9; 5 since П10, so a 5-word 💡 opens too),
// inside one sentence of one paragraph, picked either
// by a long press and a drag over the words or, the fallback, by
// "⟷ Выражение" in the word popup and a tap on the phrase's last word. The
// address is {chapter_id, paragraph, start, end} in the word numbering of a
// tap; the server cuts the words and checks the range itself.

const LONG_PRESS_MS = 350;
// Until when a click is the tail of a released long press, not a tap.
let gestureClickUntil = 0;
const MOVE_SLOP_PX = 10;
const PHRASE_MAX_WORDS = 5;
const PHRASE_PICK_TEXT = "Тапни последнее слово выражения.";
const PHRASE_RANGE_TEXT = "Выражение - от 2 до 5 слов подряд в одном предложении.";
// Like reader/sentences.py: a sentence ends at . ! ? … (closing quotes after
// it) before whitespace, unless the dot closes an abbreviation or an initial,
// and only if what follows opens a sentence (a capital, a digit, a dash or
// an opening quote before a capital). The client's cut only keeps a drag
// from growing past the sentence; the server checks the range again.
const SENTENCE_END_RE = /(?:\.\.\.|[.!?…])+[”»"’)\]]*\s/;
const NO_BREAK_ABBREVIATIONS = new Set([
  "esim", "n", "ns", "ts", "mm", "ym", "ks", "vrt", "ko", "klo", "tri", "prof", "s", "v", "nk", "huom",
]);

function isUpper(ch) {
  return ch !== ch.toLowerCase() && ch === ch.toUpperCase();
}

// Whether the gap between two words ends the sentence of `before`.
function endsSentence(before, gap, after) {
  const match = SENTENCE_END_RE.exec(gap);
  if (!match) return false;
  const punctuation = match[0].replace(/[”»"’)\]\s]+$/, "");
  if (punctuation === "." && match.index === 0) {
    if (before.length === 1 && isUpper(before)) return false;
    if (NO_BREAK_ABBREVIATIONS.has(before.toLowerCase())) return false;
  }
  // What follows the whitespace: dashes, spaces and opening quotes, then
  // the next word.
  const rest = gap.slice(match.index + match[0].length);
  if (/[^\s–—\-«„“”"'([]/.test(rest)) return false;
  const first = after.charAt(0);
  return isUpper(first) || (rest === "" && first >= "0" && first <= "9");
}

// The sentence number of each word of a paragraph's pieces
// ([gap, word, gap, word, ..., gap], words at odd indices).
function sentenceIds(pieces) {
  const ids = [];
  let id = 0;
  for (let k = 0; 2 * k + 1 < pieces.length; k += 1) {
    if (k > 0 && endsSentence(pieces[2 * k - 1], pieces[2 * k], pieces[2 * k + 1])) id += 1;
    ids.push(id);
  }
  return ids;
}

// [start, end] from the first word `anchor` towards `to`, at most
// PHRASE_MAX_WORDS words and never past the anchor's sentence.
function phraseRange(sentences, anchor, to) {
  if (to >= anchor) {
    let end = Math.min(to, anchor + PHRASE_MAX_WORDS - 1, sentences.length - 1);
    while (end > anchor && sentences[end] !== sentences[anchor]) end -= 1;
    return [anchor, end];
  }
  let start = Math.max(to, anchor - PHRASE_MAX_WORDS + 1, 0);
  while (start < anchor && sentences[start] !== sentences[anchor]) start += 1;
  return [start, anchor];
}

function paragraphWords(p) {
  return Array.from(p.querySelectorAll("span.w"));
}

function haptic() {
  try {
    if (tg && tg.HapticFeedback) tg.HapticFeedback.selectionChanged();
  } catch (_) {
    // An old client: no haptics.
  }
}

// Telegram 7.7+: a vertical drag would otherwise pull the Mini App down.
function verticalSwipes(enabled) {
  if (!tg) return;
  const call = enabled ? tg.enableVerticalSwipes : tg.disableVerticalSwipes;
  if (typeof call !== "function") return;
  try {
    call.call(tg);
  } catch (_) {
    // Not supported by this client version.
  }
}

// The long press and the drag over one chapter's text. Touch goes through
// touch events: the touchmove listener is {passive: false} and calls
// preventDefault only while a selection is on, so the chapter still scrolls
// otherwise. A mouse (web.telegram.org) goes through pointer events.
// onPhrase(p, start, end) gets the released range, onWord(span) a press
// released on its first word alone.
function phraseGesture(text, sentences, onPhrase, onWord) {
  let press = null; // {span, x, y, timer}
  let selection = null; // {p, words, anchor, start, end}

  const mark = () => {
    selection.words.forEach((word, i) =>
      word.classList.toggle("sel", i >= selection.start && i <= selection.end));
  };
  const cancelPress = () => {
    if (press) clearTimeout(press.timer);
    press = null;
  };
  const begin = (span, x, y) => {
    cancelPress();
    if (selection) return;
    press = { span, x, y, timer: setTimeout(() => select(span), LONG_PRESS_MS) };
  };
  const select = (span) => {
    press = null;
    const p = span.closest("p");
    const anchor = Number(span.dataset.i);
    closePopup();
    selection = { p, words: paragraphWords(p), anchor, start: anchor, end: anchor };
    mark();
    haptic();
    verticalSwipes(false);
    debugNote(`select on p${p.dataset.p}:${anchor}`);
  };
  const moved = (x, y) => {
    if (selection) {
      extend(x, y);
      return;
    }
    if (press && Math.hypot(x - press.x, y - press.y) > MOVE_SLOP_PX) cancelPress();
  };
  const extend = (x, y) => {
    const target = document.elementFromPoint(x, y);
    const word = target && target.closest ? target.closest("span.w") : null;
    // Another paragraph (or no word) under the finger: the range stays.
    if (!word || word.closest("p") !== selection.p) return;
    const [start, end] = phraseRange(sentences[Number(selection.p.dataset.p)], selection.anchor,
      Number(word.dataset.i));
    if (start === selection.start && end === selection.end) return;
    selection.start = start;
    selection.end = end;
    mark();
    haptic();
  };
  const finish = (cancelled) => {
    cancelPress();
    if (!selection) return false;
    const done = selection;
    selection = null;
    for (const word of done.words) word.classList.remove("sel");
    verticalSwipes(true);
    // The click a released press may still send is not a tap.
    gestureClickUntil = Date.now() + 400;
    debugNote(`select off ${done.start}-${done.end}${cancelled ? " cancelled" : ""}`);
    if (cancelled) return true;
    if (done.end > done.start) onPhrase(done.p, done.start, done.end);
    else onWord(done.words[done.anchor]);
    return true;
  };

  text.addEventListener("touchstart", (event) => {
    if (event.touches.length !== 1) {
      finish(true);
      return;
    }
    const span = event.target.closest("span.w");
    if (span) begin(span, event.touches[0].clientX, event.touches[0].clientY);
  }, { passive: true });
  text.addEventListener("touchmove", (event) => {
    // Only a selection keeps the page from scrolling.
    if (selection) event.preventDefault();
    const touch = event.touches[0];
    if (touch) moved(touch.clientX, touch.clientY);
  }, { passive: false });
  text.addEventListener("touchend", (event) => {
    if (finish(false)) event.preventDefault();
  });
  text.addEventListener("touchcancel", () => finish(true));
  // Android's own text selection and the long-press menu.
  text.addEventListener("contextmenu", (event) => event.preventDefault());

  // The mouse: the move and the release are listened to on the window while
  // the button is down, so a release outside the text ends the selection too.
  const onMove = (event) => moved(event.clientX, event.clientY);
  const onUp = () => {
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", onUp);
    window.removeEventListener("pointercancel", onCancel);
    finish(false);
  };
  const onCancel = () => {
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", onUp);
    window.removeEventListener("pointercancel", onCancel);
    finish(true);
  };
  text.addEventListener("pointerdown", (event) => {
    if (event.pointerType === "touch" || event.button !== 0) return;
    const span = event.target.closest("span.w");
    if (!span) return;
    begin(span, event.clientX, event.clientY);
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onCancel);
  });

  return { swallowsClick: () => Date.now() < gestureClickUntil };
}

// "⟷ Выражение": the popup's word is the first, the next tapped word the
// last (either way round). null when no pick is on.
let phrasePick = null;

function startPhrasePick(address) {
  if (!current) return;
  const hint = el("p", { class: "hint-line" }, PHRASE_PICK_TEXT);
  const cancel = el("button", { type: "button", class: "secondary" }, "Отмена");
  cancel.addEventListener("click", closePopup);
  popup.replaceChildren(hint, cancel);
  phrasePick = { chapterId: address.chapter_id, p: current.span.closest("p"), index: address.token, hint };
  debugNote(`pick on p${address.paragraph}:${address.token}`);
}

function pickPhraseEnd(chapterId, sentences, word) {
  const pick = phrasePick;
  const p = word.closest("p");
  if (pick.chapterId !== chapterId || p !== pick.p) {
    pick.hint.textContent = `${PHRASE_RANGE_TEXT} ${PHRASE_PICK_TEXT}`;
    return;
  }
  const [start, end] = phraseRange(sentences[Number(p.dataset.p)], pick.index, Number(word.dataset.i));
  if (end === start) {
    pick.hint.textContent = `${PHRASE_RANGE_TEXT} ${PHRASE_PICK_TEXT}`;
    return;
  }
  openPhrase(chapterId, p, start, end);
}

function phraseErrorText(error) {
  if (error instanceof ApiError && error.status === 400 && error.reason === "bad_range") return PHRASE_RANGE_TEXT;
  if (error instanceof ApiError && error.status === 503 && error.reason === "no_openai") {
    return "Выражения сейчас не перевести: OpenAI не подключён.";
  }
  return errorText(error);
}

// The phrase popup: POST /api/phrase {chapter_id, paragraph, start, end},
// aborted like a word's lookup when the popup closes. The one way a range is
// marked and asked about: a released drag, the two-tap fallback and the
// popup's 💡 all come here.
function openPhrase(chapterId, p, start, end) {
  const address = { chapter_id: chapterId, paragraph: Number(p.dataset.p), start, end };
  const key = `${chapterId}:${address.paragraph}:${start}-${end}`;
  if (current && current.key === key) return;
  closePopup();
  const spans = paragraphWords(p).slice(start, end + 1);
  const mine = { key, span: spans[spans.length - 1], spans, controller: new AbortController(), looked: false };
  current = mine;
  for (const span of spans) span.classList.add("active");
  popup.replaceChildren(el("p", { class: "muted" }, "загружаю…"));
  popup.hidden = false;
  document.body.classList.add("with-popup");
  setBack(closePopup);
  keepVisible(mine.span);
  api("api/phrase", { body: address, signal: mine.controller.signal })
    .then((data) => {
      if (current !== mine) return;
      mine.looked = true;
      renderPhrase(data, address);
    })
    .catch((error) => {
      if (current !== mine || error.name === "AbortError") return;
      mine.looked = true;
      mine.key = null;
      popup.replaceChildren(el("p", { class: "muted" }, phraseErrorText(error)));
    });
}

// is_idiom true: a set phrase in its dictionary form; false: a free
// combination, kept as it stands in the text (П10).
function phraseKindText(isIdiom) {
  return isIdiom ? "устойчивое выражение" : "как в тексте";
}

// A phrase's word-by-word breakdown (П10): [{surface, lemma, form_ru,
// translation_ru}], from /api/phrase, a card or a note. Anything else (an
// old card, another kind) is no breakdown.
function phraseWords(words) {
  if (!Array.isArray(words)) return [];
  const text = (value) => (typeof value === "string" ? value : "");
  return words
    .filter((word) => word && typeof word === "object" && text(word.surface))
    .map((word) => ({ surface: word.surface, lemma: text(word.lemma), form_ru: text(word.form_ru),
      translation_ru: text(word.translation_ru) }));
}

// "vilahtelevista — vilahdella «мелькать», причастие наст. вр. ..."; an
// unknown lemma ("") leaves the surface alone.
function breakdownRow(word) {
  const row = el("li", {}, el("span", { lang: "fi" }, word.surface));
  if (word.lemma) row.append(" — ", el("b", { lang: "fi" }, word.lemma));
  if (word.translation_ru) row.append(`${word.lemma ? "" : " —"} «${word.translation_ru}»`);
  if (word.form_ru) row.append(`, ${word.form_ru}`);
  return row;
}

function breakdownList(words) {
  return el("ul", { class: "breakdown" }, ...words.map(breakdownRow));
}

// The popup's "Разбор": open with up to BREAKDOWN_OPEN_MAX words, folded
// (a tap on "Разбор" opens it) when longer, so the popup stays short.
const BREAKDOWN_OPEN_MAX = 3;

function breakdownDetails(words) {
  const details = el("details", { class: "breakdown-box" }, el("summary", {}, "Разбор"), breakdownList(words));
  if (words.length <= BREAKDOWN_OPEN_MAX) details.open = true;
  return details;
}

// note_ru: what governs the form ("-sta здесь от kiihottua jostakin ..."),
// or nothing.
function noteLine(noteRu) {
  return typeof noteRu === "string" && noteRu ? el("p", { class: "note-ru muted small" }, noteRu) : null;
}

// The server's better pick (П10): {start, end, surface, phrase_ru}, word
// numbers of the same paragraph. Kept only if it can be marked: 2 to
// PHRASE_MAX_WORDS words that exist in p.
function phraseSuggestion(data, p) {
  const suggestion = data.suggestion;
  if (!suggestion || typeof suggestion !== "object") return null;
  const { start, end } = suggestion;
  if (!Number.isInteger(start) || !Number.isInteger(end)) return null;
  if (start < 0 || end <= start || end - start + 1 > PHRASE_MAX_WORDS) return null;
  const words = paragraphWords(p);
  if (end >= words.length) return null;
  const surface = typeof suggestion.surface === "string" && suggestion.surface
    ? suggestion.surface
    : words.slice(start, end + 1).map((word) => word.textContent).join(" ");
  return { start, end, surface, phraseRu: typeof suggestion.phrase_ru === "string" ? suggestion.phrase_ru : "" };
}

function renderPhrase(data, address) {
  const p = current.span.closest("p");
  const surface = data.surface || data.phrase_fi || "";
  const nodes = [el("p", { class: "lemma" }, el("b", { lang: "fi" }, data.phrase_fi))];
  // A set phrase in its dictionary form: how it stands in the text, too. A
  // free combination is the text already (maybe its first letter lowered).
  if (data.surface && data.surface.toLowerCase() !== String(data.phrase_fi || "").toLowerCase()) {
    nodes.push(el("p", { class: "muted small" }, "в тексте: ", el("span", { lang: "fi" }, data.surface)));
  }
  nodes.push(
    el("p", { class: "translation" }, data.translation_ru),
    el("p", { class: "form muted" }, phraseKindText(data.is_idiom)),
  );
  const words = phraseWords(data.words);
  if (words.length) nodes.push(breakdownDetails(words));
  nodes.push(noteLine(data.note_ru));
  // 💡: the same range marking and /api/phrase as a released drag.
  const suggestion = phraseSuggestion(data, p);
  if (suggestion) {
    const better = el("button", { class: "suggestion secondary", type: "button" },
      `💡 Лучше учить: ${suggestion.surface}${suggestion.phraseRu ? ` — ${suggestion.phraseRu}` : ""}`);
    better.addEventListener("click", (event) => {
      // The popup is redrawn at once: not a tap outside it.
      event.stopPropagation();
      openPhrase(address.chapter_id, p, suggestion.start, suggestion.end);
    });
    nodes.push(better);
  }
  nodes.push(sentenceLine(data.sentence_ru));
  const copyStatus = el("p", { class: "muted small copy-status" });
  nodes.push(sentenceCopy(sentenceText(p, address.start), copyStatus));
  const unknown = Array.isArray(data.unknown_words) ? data.unknown_words.filter(Boolean) : [];
  if (unknown.length) {
    nodes.push(el("p", { class: "warn small" }, "⚠️ Словарь не знает: ",
      el("span", { lang: "fi" }, unknown.join(", ")), ". Может, это имя или ошибка перевода. Проверь."));
  }
  const speak = el("button", { class: "speak", type: "button", "aria-label": "Произнести" }, "🔊");
  const speakError = el("p", { class: "muted small" });
  speak.addEventListener("click", () =>
    playSound(speak, speakError, (signal) => request("api/phrase/tts", { body: address, signal })));
  // 📋 the phrase as it stands in the text.
  const copy = copyButton(() => surface, copyStatus, "Копировать выражение");
  const add = el("button", { class: "add", type: "button", "aria-label": "В колоду" }, "➕");
  const addError = el("p", { class: "muted small" });
  if (data.in_deck) markAdded(add, "duplicate");
  else add.addEventListener("click", () => addCard(() => api("api/phrase/cards", { body: address }), add, addError));
  nodes.push(el("div", { class: "actions" }, speak, copy, add), speakError, copyStatus, addError);
  popup.replaceChildren(...nodes.filter(Boolean));
  keepVisible(current.span);
}

// --- 📋 copy (П10, 10.8) ------------------------------------------------------
// navigator.clipboard.writeText inside the tap; if it is missing or refuses,
// a hidden textarea and execCommand("copy"); if that fails too, the text is
// shown selected under the buttons with "Скопируй вручную". status is the
// line the outcome is written to.

const COPIED_TEXT = "Скопировано";
const COPY_BY_HAND_TEXT = "Скопируй вручную: ";
const COPIED_MS = 1500;
let copiedShown = 0;

function copyButton(getText, status, label, caption = "📋") {
  const button = el("button", { class: "copy", type: "button", "aria-label": label }, caption);
  button.addEventListener("click", () => copyText(getText(), status));
  return button;
}

// The Finnish sentence's own 📋, on a line of its own (none without text).
function sentenceCopy(sentence, status) {
  if (!sentence) return null;
  return el("div", { class: "sentence-copy" },
    copyButton(() => sentence, status, "Копировать предложение", "📋 предложение целиком"));
}

function copyText(text, status) {
  if (!text) return;
  const copied = () => {
    copiedShown += 1;
    const mine = copiedShown;
    status.replaceChildren(COPIED_TEXT);
    setTimeout(() => {
      if (copiedShown === mine && status.textContent === COPIED_TEXT) status.replaceChildren();
    }, COPIED_MS);
  };
  const fallback = () => {
    if (legacyCopy(text)) copied();
    else copyByHand(text, status);
  };
  const clipboard = navigator.clipboard;
  if (clipboard && typeof clipboard.writeText === "function") {
    let pending = null;
    try {
      pending = clipboard.writeText(text);
    } catch (_) {
      pending = null;
    }
    if (pending && typeof pending.then === "function") {
      pending.then(copied, fallback);
      return;
    }
  }
  fallback();
}

// The old way: a hidden, read-only textarea (no keyboard) selected and
// copied. False when the browser refuses.
function legacyCopy(text) {
  const area = el("textarea", { class: "copy-buffer", readonly: "", "aria-hidden": "true", tabindex: "-1" });
  area.value = text;
  document.body.append(area);
  let ok = false;
  try {
    area.select();
    area.setSelectionRange(0, area.value.length);
    ok = document.execCommand("copy") === true;
  } catch (_) {
    ok = false;
  }
  area.remove();
  try {
    window.getSelection().removeAllRanges();
  } catch (_) {
    // No selection API: nothing to clear.
  }
  return ok;
}

function copyByHand(text, status) {
  const node = el("span", { class: "copy-manual", lang: "fi" }, text);
  status.replaceChildren(COPY_BY_HAND_TEXT, node);
  try {
    window.getSelection().selectAllChildren(node);
  } catch (_) {
    // The text is there to select by hand.
  }
}

// --- learning (П5) ------------------------------------------------------------
// Screens: deck (only with more than one deck) -> side -> debt (if the
// server asks) -> card -> end. The session's queue lives on the server; the
// page holds one card at a time.

const SIDES = [
  ["fi", "🇫🇮 Финский"],
  ["ru", "🇷🇺 Русский"],
  ["mix", "🔀 Вперемешку"],
];
// FSRS ratings: "✗ Забыл" is Again (not Hard: Hard still counts as
// remembered), "✓ Помню" is Good. Hard and Easy are small buttons.
const RATING = { again: 1, hard: 2, good: 3, easy: 4 };
const SESSION_GONE_TEXT = "Сессия прервалась.";

// deckId: null means all decks. session: the server's id of the session.
// fromDeck: the deck screen "📚 Учить эту колоду" was tapped on (П6), where
// the side choice goes back to; null when learning started from the tab.
// fromFolder: the same for "📚 Учить колоду папки" (П11), the folder's id.
const learn = { decks: [], deckId: null, side: null, session: null, fromDeck: null, fromFolder: null };

function loading() {
  return el("p", { class: "muted" }, "загружаю…");
}

function isConflict(error, reason) {
  return error instanceof ApiError && error.status === 409 && error.reason === reason;
}

// The session cannot go on: replaced or lost on the server (409
// session_gone), or its card is gone (404: deleted after a lost answer).
function isSessionLost(error) {
  return isConflict(error, "session_gone") || (error instanceof ApiError && error.status === 404);
}

function showLearnError(error) {
  if (isConflict(error, "session_gone")) {
    showSessionGone();
    return;
  }
  navigate(learn.side ? showSides : null);
  show(el("p", { class: "muted" }, errorText(error)));
}

async function showLearn() {
  const view = navigate(null);
  learn.fromDeck = null;
  learn.fromFolder = null;
  show(switcher("learn"), loading());
  let data;
  try {
    data = await api("api/learn/decks");
  } catch (error) {
    if (view === navigation) showLearnError(error);
    return;
  }
  if (view !== navigation) return;
  learn.decks = data.decks || [];
  if (learn.decks.length > 1) {
    showDecks();
  } else {
    // One deck (or none) needs no choice.
    learn.deckId = learn.decks.length === 1 ? learn.decks[0].id : null;
    showSides();
  }
}

function showDecks() {
  navigate(null);
  const list = el("ul", { class: "chapters" });
  const item = (label, deckId) =>
    el("li", { class: "ready", onclick: () => pickDeck(deckId) }, el("span", {}, label));
  for (const deck of learn.decks) list.append(item(deck.name, deck.id));
  list.append(item("Все", null));
  show(switcher("learn"), el("h1", {}, "Какую колоду?"), list);
}

function pickDeck(deckId) {
  learn.deckId = deckId;
  showSides();
}

function showSides() {
  // From a deck screen back goes to that deck. Otherwise the deck picker is
  // one step back only when there was a choice.
  const { fromDeck, fromFolder } = learn;
  navigate(fromDeck ? () => showDeck(fromDeck)
    : fromFolder ? () => showFolder(fromFolder)
      : learn.decks.length > 1 ? showDecks : null);
  const buttons = SIDES.map(([side, label]) =>
    el("button", { type: "button", onclick: () => startSession(side) }, label));
  show(
    switcher("learn"),
    el("h1", {}, "Какой стороной?"),
    el("p", { class: "muted small" }, "🇫🇮 - финское слово, вспомни перевод. 🇷🇺 - наоборот."),
    el("div", { class: "choices" }, ...buttons),
  );
}

async function startSession(side) {
  learn.side = side;
  learn.session = null;
  const view = navigate(showSides);
  show(loading());
  let data;
  try {
    data = await api("api/learn/start", { body: { deck_id: learn.deckId, side } });
  } catch (error) {
    if (view !== navigation) return;
    // The deck was deleted after the list loaded: load the decks again.
    if (error instanceof ApiError && error.status === 404) showLearn();
    else showLearnError(error);
    return;
  }
  if (view === navigation) showState(data);
}

// Every learning answer is one of these states.
function showState(data) {
  if (data.session) learn.session = data.session;
  if (data.state === "card") showCard(data);
  else if (data.state === "debt") showDebt(data);
  else if (data.state === "end") showEnd(data);
  else showMessage(data.text || "Сейчас нечего повторять.");
}

function showMessage(text) {
  navigate(showSides);
  show(
    el("p", { class: "message" }, text),
    el("button", { type: "button", class: "secondary", onclick: showSides }, "Назад"),
  );
}

function showSessionGone() {
  navigate(showSides);
  show(
    el("p", { class: "message" }, SESSION_GONE_TEXT),
    el("button", { type: "button", onclick: () => startSession(learn.side) }, "Начать заново"),
  );
}

function showDebt(data) {
  const view = navigate(showSides);
  const errorNode = el("p", { class: "muted small" });
  const buttons = [];
  const choose = (action) => {
    if (buttons.some((button) => button.disabled)) return;
    for (const button of buttons) button.disabled = true;
    errorNode.textContent = "";
    api("api/learn/debt", { body: { session: learn.session, action } })
      .then((answer) => {
        if (view === navigation) showState(answer);
      })
      .catch((error) => {
        if (view !== navigation) return;
        if (isSessionLost(error)) {
          showSessionGone();
          return;
        }
        for (const button of buttons) button.disabled = false;
        errorNode.textContent = errorText(error);
      });
  };
  buttons.push(
    el("button", { type: "button", onclick: () => choose("batch") }, "Заниматься как обычно"),
    el("button", { type: "button", class: "secondary", onclick: () => choose("defer") },
      "Отложить остальное"),
  );
  show(
    el("p", { class: "message" },
      `Просрочено ${data.overdue} карточек - это много за одну сессию.\n` +
        `Разгребать как обычно (по ${data.max_cards} за раз) ` +
        `или отложить остальное на ${data.postpone_days} дн.?`),
    el("div", { class: "choices" }, ...buttons),
    errorNode,
  );
}

function showEnd(data) {
  navigate(showSides);
  const errorNode = el("p", { class: "muted small" });
  const nodes = [
    el("p", { class: "message" }, data.text || `Сессия окончена: ${data.reviewed} пройдено.`),
  ];
  if (data.can_undo) {
    const undo = el("button", { type: "button", class: "undo" }, "↩ Отменить");
    undo.addEventListener("click", () => undoLast(undo, errorNode, null));
    nodes.push(undo);
  }
  nodes.push(
    errorNode,
    el("div", { class: "choices" },
      el("button", { type: "button", onclick: showSides }, "Ещё сессия"),
      el("button", { type: "button", class: "secondary", onclick: showTexts }, "📄 Тексты")),
  );
  show(...nodes);
}

// The two faces of a card, by its type (plan, "Карточка в ответе"). front:
// the prompt; answer: the main line of the back; label: the form's name;
// context: a sentence under the prompt (a phrase's, П9).
function cardText(card) {
  // A phrase (kind "pattern", П9): learnt in its context. 🇫🇮 shows the
  // dictionary form over the book's sentence with the phrase marked, the
  // back the translation and the original sentence; 🇷🇺 the translation over
  // the original sentence, the back the dictionary form and the Finnish one.
  if (card.kind === "pattern") {
    if (card.type === "production") {
      return { flag: "🇷🇺", front: card.translation_ru, frontLang: "ru", answer: card.lemma, answerLang: "fi",
        context: card.example_ru ? () => el("p", { class: "example muted" }, card.example_ru) : null,
        contextField: "example_ru" };
    }
    return { flag: "🇫🇮", front: card.lemma, frontLang: "fi", answer: card.translation_ru, answerLang: "ru",
      context: card.example_fi ? () => phraseExample(card) : null, contextField: "example_fi" };
  }
  if (card.type === "production") {
    return { flag: "🇷🇺", front: card.translation_ru, frontLang: "ru", answer: card.lemma, answerLang: "fi" };
  }
  if (card.type === "inflection") {
    // A form with no task: the lemma on both sides.
    if (!card.cue || !card.form_answer) {
      return { flag: "🇫🇮", front: card.lemma, frontLang: "fi", answer: card.lemma, answerLang: "fi" };
    }
    return {
      flag: "🇫🇮",
      front: `${card.lemma} → ${card.cue}`,
      frontLang: "fi",
      answer: card.form_answer,
      answerLang: "fi",
      label: card.form_label ? `✅ ${card.form_label}` : null,
    };
  }
  return { flag: "🇫🇮", front: card.lemma, frontLang: "fi", answer: card.translation_ru, answerLang: "ru" };
}

// The phrase's book sentence with the phrase marked: phrase_span is
// [start, end] (or {start, end}) in characters of example_fi, counted by
// code points as Python does. A span that does not fit marks nothing.
function phraseExample(card) {
  const chars = Array.from(card.example_fi);
  const span = card.phrase_span;
  const [start, end] = Array.isArray(span) ? span : span && typeof span === "object" ? [span.start, span.end] : [];
  const node = el("p", { class: "example", lang: "fi" });
  if (Number.isInteger(start) && Number.isInteger(end) && start >= 0 && start < end && end <= chars.length) {
    node.append(chars.slice(0, start).join(""), el("mark", { class: "phrase" }, chars.slice(start, end).join("")),
      chars.slice(end).join(""));
  } else {
    node.append(card.example_fi);
  }
  return node;
}

function showCard(data) {
  const view = navigate(showSides);
  const card = data.card;
  const text = cardText(card);
  const ui = { view, card, revealed: false, flipped: false, busy: false, buttons: [] };

  const done = (data.progress && data.progress.done) || 0;
  const total = (data.progress && data.progress.total) || 0;
  const fill = el("div", { class: "progress-fill" });
  fill.style.width = `${total ? Math.round((100 * done) / total) : 0}%`;
  const progress = el("div", { class: "learn-progress" },
    el("div", { class: "progress-bar" }, fill),
    el("span", { class: "muted small" }, `${done} / ${total}`));

  const front = el("div", { class: "face front" },
    el("p", { class: "flag" }, text.flag),
    el("p", { class: "prompt", lang: text.frontLang }, text.front),
    text.context ? text.context() : null);
  const back = el("div", { class: "face back" },
    el("p", { class: "muted small", lang: text.frontLang }, text.front),
    el("p", { class: "answer", lang: text.answerLang }, text.answer),
    text.label ? el("p", { class: "muted small", lang: "fi" }, text.label) : null);
  // A phrase's back (П10): its word-by-word breakdown and what governs the
  // form, under the answer. Old cards have neither: nothing is added.
  if (card.kind === "pattern") {
    const words = phraseWords(card.words);
    if (words.length) back.append(breakdownList(words));
    const note = noteLine(card.note_ru);
    if (note) back.append(note);
  }
  // A phrase's sentence has the phrase marked (П9). The sentence the front
  // already showed as context is not repeated: a phrase's (or an /add
  // construction's) back is the answer and the other side's sentence.
  if (card.example_fi && text.contextField !== "example_fi") {
    back.append(card.kind === "pattern" ? phraseExample(card) : el("p", { class: "example", lang: "fi" }, card.example_fi));
  }
  if (card.example_ru && text.contextField !== "example_ru") {
    back.append(el("p", { class: "example muted" }, card.example_ru));
  }
  const speakError = el("p", { class: "muted small" });
  // 🔊 the example, 📋 the word (or phrase) and 📋 the example (П10, 10.8).
  const copyStatus = el("p", { class: "muted small copy-status" });
  const tools = el("div", { class: "card-tools" });
  if (card.example_fi) {
    const speak = el("button", { class: "speak", type: "button", "aria-label": "Произнести пример" }, "🔊");
    speak.addEventListener("click", () =>
      playSound(speak, speakError, (signal) =>
        request("api/learn/tts", { body: { session: learn.session, card_id: card.id }, signal })
          .catch((error) => {
            // The sound's 409 session_gone ends the session like a rating's.
            if (isConflict(error, "session_gone") && view === navigation) showSessionGone();
            throw error;
          })));
    tools.append(speak);
  }
  if (card.lemma) {
    tools.append(copyButton(() => card.lemma, copyStatus,
      card.kind === "pattern" ? "Копировать выражение" : "Копировать слово",
      card.kind === "pattern" ? "📋 выражение" : "📋 слово"));
  }
  if (card.example_fi) {
    tools.append(copyButton(() => card.example_fi, copyStatus, "Копировать пример", "📋 пример"));
  }
  back.append(tools, speakError, copyStatus);
  ui.inner = el("div", { class: "flashcard-inner" }, front, back);
  ui.node = el("div", { class: "flashcard", role: "button", tabindex: "0",
    "aria-label": "Карточка: нажми, чтобы перевернуть" }, ui.inner);
  // A tap flips; 🔊 on the back is its own button.
  ui.node.addEventListener("click", (event) => {
    if (event.target.closest("button")) return;
    // 📋's last resort shows the text to select by hand: a tap on it, or a
    // selection made on the card, is not a flip.
    if (event.target.closest(".copy-manual") || hasSelectionIn(ui.node)) return;
    flip(ui);
  });

  const rateButton = (label, rating, cls) => {
    const button = el("button", { type: "button", class: cls }, label);
    button.addEventListener("click", () => rate(ui, rating));
    ui.buttons.push(button);
    return button;
  };
  ui.rateArea = el("div", { class: "rate", hidden: "" },
    rateButton("✗ Забыл", RATING.again, "again"),
    rateButton("✓ Помню", RATING.good, "good"),
    rateButton("Трудно", RATING.hard, "fine"),
    rateButton("Легко", RATING.easy, "fine"));
  ui.hint = el("p", { class: "muted small hint" }, "Нажми на карточку, чтобы увидеть ответ.");
  ui.error = el("p", { class: "muted small" });

  // ↩ on a line of its own under the card and the rating buttons.
  const nodes = [progress, ui.node, ui.hint, ui.rateArea];
  if (data.can_undo) {
    const undo = el("button", { type: "button", class: "undo" }, "↩ Отменить");
    undo.addEventListener("click", () => undoLast(undo, ui.error, ui));
    ui.buttons.push(undo);
    nodes.push(undo);
  }
  nodes.push(ui.error);
  show(...nodes);
  cardView = ui;
}

// Whether some text inside node is selected (not just a caret).
function hasSelectionIn(node) {
  const selection = window.getSelection ? window.getSelection() : null;
  if (!selection || selection.isCollapsed || selection.rangeCount === 0) return false;
  return node.contains(selection.getRangeAt(0).commonAncestorContainer);
}

function flip(ui) {
  if (ui.busy || ui !== cardView) return;
  ui.flipped = !ui.flipped;
  ui.revealed = true;
  ui.inner.classList.toggle("flipped", ui.flipped);
  ui.rateArea.hidden = false;
  ui.hint.hidden = true;
}

function setBusy(ui, busy) {
  ui.busy = busy;
  for (const button of ui.buttons) button.disabled = busy;
}

// One rating per card: busy is set before the request leaves, so a second
// key or button press while it is in flight sends nothing.
function rate(ui, rating) {
  if (ui.busy || !ui.revealed || ui !== cardView) return;
  setBusy(ui, true);
  ui.error.textContent = "";
  api("api/learn/review", { body: { session: learn.session, card_id: ui.card.id, rating } })
    .then((data) => {
      if (ui.view === navigation) showState(data);
    })
    .catch((error) => {
      if (ui.view !== navigation) return;
      // Stale: this card was rated already (another tab, a lost answer).
      // The body is the session's current state: redraw it, no message.
      if (isConflict(error, "stale") && error.body && error.body.state) {
        showState(error.body);
        return;
      }
      if (isSessionLost(error)) {
        showSessionGone();
        return;
      }
      setBusy(ui, false);
      ui.error.textContent = errorText(error);
    });
}

// ↩: on the next card (ui is its view) and on the end screen (ui is null).
function undoLast(button, errorNode, ui) {
  if (button.disabled || (ui && ui.busy)) return;
  if (ui) setBusy(ui, true);
  else button.disabled = true;
  errorNode.textContent = "";
  const view = navigation;
  api("api/learn/undo", { body: { session: learn.session } })
    .then((data) => {
      if (view === navigation) showState(data);
    })
    .catch((error) => {
      if (view !== navigation) return;
      if (isSessionLost(error)) {
        showSessionGone();
        return;
      }
      if (ui) setBusy(ui, false);
      else button.disabled = false;
      if (isConflict(error, "nothing_to_undo")) button.hidden = true;
      else errorNode.textContent = errorText(error);
    });
}

// --- decks (П6) ---------------------------------------------------------------
// Screens: the deck list (and the search over all decks) -> a deck -> a
// word. Nothing is cached: every screen asks the server again, so the lists
// and counters are fresh after an edit, a move or a delete.

const NOTES_PAGE = 50;
const SEARCH_DELAY_MS = 250;
const DECK_NAME_MAX = 64;
const MONTHS = ["янв", "фев", "мар", "апр", "мая", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"];
// A card's line on the word screen; an inflection card shows its form.
const CARD_SIDE = { recognition: "🇫🇮→🇷🇺", production: "🇷🇺→🇫🇮" };
const DECK_GONE_TEXT = "Колода уже удалена.";
const NOTE_GONE_TEXT = "Слово уже удалено.";
const DECK_NAME_TEXT = `Название - от 1 до ${DECK_NAME_MAX} символов.`;
const EMPTY_VALUE_TEXT = "Пустое значение не сохраню - напиши текст ещё раз.";

function isNotFound(error) {
  return error instanceof ApiError && error.status === 404;
}

// One request at a time on a screen: from the tap until the answer every
// action button of the screen is disabled, as the rating buttons are.
function makeGuard() {
  return { busy: false, buttons: [] };
}

function guardButton(guard, button) {
  guard.buttons.push(button);
  return button;
}

function setGuard(guard, busy) {
  guard.busy = busy;
  for (const button of guard.buttons) button.disabled = busy;
}

// tg.showConfirm (Telegram 6.2+), else the browser's confirm. A second tap
// while the dialog is open asks nothing: Telegram throws on a second popup.
let confirmOpen = false;

function askConfirm(text, onYes) {
  if (confirmOpen) return;
  const telegramConfirm =
    tg && typeof tg.showConfirm === "function" && (!tg.isVersionAtLeast || tg.isVersionAtLeast("6.2"));
  if (telegramConfirm) {
    confirmOpen = true;
    try {
      tg.showConfirm(text, (ok) => {
        confirmOpen = false;
        if (ok) onYes();
      });
      return;
    } catch (_) {
      confirmOpen = false;
    }
  }
  if (window.confirm(text)) onYes();
}

// A screen with one message and a way back: a deck or word deleted
// elsewhere, or a load that failed.
function showNotice(text, back) {
  navigate(back);
  show(
    el("p", { class: "message" }, text),
    el("button", { type: "button", class: "secondary", onclick: back }, "Назад"),
  );
}

function deckCounters(deck) {
  return `слов ${deck.notes} · к повторению ${deck.due}`;
}

function deckCaption(chapter) {
  return `📖 ${chapter.book_title}, гл. ${chapter.number}`;
}

function searchField(placeholder, value) {
  const input = el("input", {
    type: "search",
    class: "search",
    placeholder,
    autocomplete: "off",
    enterkeyhint: "search",
    "aria-label": placeholder,
  });
  input.value = value;
  return input;
}

// Asks /api/notes/search a moment after the last keystroke. An answer to an
// older query, or one that comes after the user has left the screen, is
// dropped. on.results(notes, q), on.empty(), on.error(error).
function liveSearch(input, view, on) {
  let timer = null;
  let asked = 0;
  const run = () => {
    clearTimeout(timer);
    asked += 1;
    const mine = asked;
    const q = input.value.trim();
    if (!q) {
      on.empty();
      return;
    }
    timer = setTimeout(() => {
      api(`api/notes/search?q=${encodeURIComponent(q)}`)
        .then((data) => {
          if (mine === asked && view === navigation) on.results(data.notes || [], q);
        })
        .catch((error) => {
          if (mine === asked && view === navigation) on.error(error);
        });
    }, SEARCH_DELAY_MS);
  };
  input.addEventListener("input", run);
  return run;
}

// "лемма — перевод"; in the search the deck's name under it (null: a note
// from before decks, in no deck).
function noteItem(note, back, withDeck) {
  const text = el("span", {}, el("b", { lang: "fi" }, note.lemma), ` — ${note.translation_ru}`);
  if (withDeck) {
    text.append(el("br"), el("span", { class: "muted small" },
      note.deck ? `🗂 ${note.deck.name}` : "без колоды"));
  }
  return el("li", { class: "ready", onclick: () => showNote(note.id, back) }, text);
}

// An input with "Сохранить" and "Отмена" under it and the error line under
// those; Enter saves, Esc cancels. onSubmit(value, editor) gets the trimmed value; while its request
// runs the screen's guard keeps every button disabled and the save button
// reads "…".
function inlineEditor(guard, { value = "", placeholder = "", maxLength = 0, label = "Сохранить",
  onSubmit, onCancel }) {
  const input = el("input", { type: "text", class: "field", placeholder, autocomplete: "off",
    "aria-label": placeholder || label });
  if (maxLength) input.maxLength = maxLength;
  input.value = value;
  const save = guardButton(guard, el("button", { type: "button" }, label));
  const cancel = guardButton(guard, el("button", { type: "button", class: "secondary" }, "Отмена"));
  const error = el("p", { class: "error small" });
  const editor = { input, save, error, label, guard };
  const submit = () => {
    if (!guard.busy) onSubmit(input.value.trim(), editor);
  };
  // "Отмена", Esc, a tap outside the field and the BackButton (П10, 10.7).
  const cancelEdit = () => {
    if (guard.busy) return;
    if (openEdit && openEdit.editor === editor) openEdit = null;
    onCancel();
  };
  save.addEventListener("click", submit);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      submit();
    } else if (event.key === "Escape") {
      event.preventDefault();
      cancelEdit();
    }
  });
  cancel.addEventListener("click", cancelEdit);
  editor.node = el("div", { class: "editor" }, input, el("div", { class: "pair" }, save, cancel), error);
  // One field open at a time: this one is now the one a tap outside closes.
  openEdit = { editor, cancel: cancelEdit };
  return editor;
}

// "Отмена" of the open field, unless there is none, it has left the page
// (saved, or closed by its own screen) or its edit is already sent (the
// lemma's "…" while the model works: that request is not cancelled). True
// when it closed.
function cancelOpenEdit() {
  const edit = openEdit;
  if (!edit) return false;
  if (!edit.editor.node.isConnected) {
    openEdit = null;
    return false;
  }
  if (edit.editor.guard.busy) return false;
  edit.cancel();
  return true;
}

// 10.7: while a field is open, a tap anywhere but the field and its
// "Сохранить"/"Отмена" is "Отмена", and only that: the tapped button (🔊,
// "📂 Перенести", "🗑 Удалить", another ✍️...) does nothing. Caught on the
// click in the capture phase, before any handler of the page: a click is a
// real tap, a finger that scrolls the page sends none, so a scroll keeps
// the field and what is typed in it.
document.addEventListener("click", (event) => {
  if (!openEdit || !(event.target instanceof Node)) return;
  if (openEdit.editor.node.contains(event.target)) return;
  if (!cancelOpenEdit()) return;
  event.preventDefault();
  event.stopImmediatePropagation();
}, true);

function editorBusy(editor, busy) {
  setGuard(editor.guard, busy);
  editor.input.readOnly = busy;
  editor.save.textContent = busy ? "…" : editor.label;
  if (busy) editor.error.textContent = "";
}

// One edit from an editor: send() makes the request, done() runs on
// success (it always moves on: the screen is asked for again), a failure
// goes under the field through errorFor(error).
function submitEdit(editor, view, send, done, errorFor) {
  if (editor.guard.busy) return;
  editorBusy(editor, true);
  send()
    .then((data) => {
      if (view === navigation) done(data);
    })
    .catch((error) => {
      if (view !== navigation) return;
      editorBusy(editor, false);
      editor.error.textContent = errorFor(error);
    });
}

function deckNameErrorText(error) {
  if (error instanceof ApiError && error.status === 422) return DECK_NAME_TEXT;
  if (isNotFound(error)) return DECK_GONE_TEXT;
  return errorText(error);
}

// --- the deck list ------------------------------------------------------------

async function showDeckList() {
  const view = navigate(null);
  show(switcher("decks"), loading());
  let data;
  try {
    data = await api("api/decks");
  } catch (error) {
    if (view === navigation) show(switcher("decks"), el("p", { class: "muted" }, errorText(error)));
    return;
  }
  if (view !== navigation) return;
  const search = searchField("Поиск по всем колодам", "");
  // The first letter typed moves on to the search screen with it.
  search.addEventListener("input", () => {
    if (search.value.trim()) showSearch(search.value);
  });
  const list = el("ul", { class: "chapters decks" });
  for (const deck of data.decks) list.append(deckItem(deck));
  show(switcher("decks"), search, list, newDeckBlock(view));
}

function deckItem(deck) {
  const text = el("span", {}, deck.name, el("br"), el("span", { class: "muted small" }, deckCounters(deck)));
  if (deck.chapter) text.append(el("br"), el("span", { class: "muted small" }, deckCaption(deck.chapter)));
  return el("li", { class: "ready", onclick: () => showDeck(deck.id) }, text);
}

// "➕ Новая колода": the name is typed right under the list.
function newDeckBlock(view) {
  const block = el("div", { class: "new-deck" });
  const open = el("button", { type: "button", class: "secondary" }, "➕ Новая колода");
  open.addEventListener("click", () => {
    const editor = inlineEditor(makeGuard(), {
      placeholder: "Название колоды",
      maxLength: DECK_NAME_MAX,
      label: "Создать",
      onCancel: () => block.replaceChildren(open),
      onSubmit: (name, ed) => {
        if (!name) {
          ed.error.textContent = DECK_NAME_TEXT;
          return;
        }
        submitEdit(ed, view, () => api("api/decks", { body: { name } }), () => showDeckList(),
          deckNameErrorText);
      },
    });
    block.replaceChildren(editor.node);
    editor.input.focus();
  });
  block.append(open);
  return block;
}

// --- search over all decks ----------------------------------------------------

// focus: false when coming back from a word - the keyboard would cover the
// results.
function showSearch(query, focus = true) {
  const view = navigate(showDeckList);
  const input = searchField("Поиск по всем колодам", query);
  const status = el("p", { class: "muted small" });
  const list = el("ul", { class: "chapters words" });
  const run = liveSearch(input, view, {
    results: (notes, q) => {
      list.replaceChildren(...notes.map((note) => noteItem(note, () => showSearch(q, false), true)));
      status.textContent = notes.length ? "" : "Ничего не нашла.";
    },
    empty: () => {
      list.replaceChildren();
      status.textContent = "Слово по-фински или по-русски, во всех колодах.";
    },
    error: (error) => {
      list.replaceChildren();
      status.textContent = errorText(error);
    },
  });
  show(el("h1", {}, "Поиск"), input, status, list);
  if (focus) {
    input.focus();
    try {
      input.setSelectionRange(input.value.length, input.value.length);
    } catch (_) {
      // An input type without a caret API: the focus is enough.
    }
  }
  run();
}

// --- one deck -----------------------------------------------------------------

// query: the search in the deck, kept when coming back from a word.
async function showDeck(deckId, query = "") {
  const view = navigate(showDeckList);
  show(loading());
  let decks;
  let page;
  try {
    // The counters come with the deck list (there is no one-deck GET).
    [decks, page] = await Promise.all([
      api("api/decks"),
      api(`api/decks/${encodeURIComponent(deckId)}/notes?offset=0&limit=${NOTES_PAGE}`),
    ]);
  } catch (error) {
    if (view !== navigation) return;
    showNotice(isNotFound(error) ? DECK_GONE_TEXT : errorText(error), showDeckList);
    return;
  }
  if (view !== navigation) return;
  const deck = decks.decks.find((item) => item.id === deckId);
  if (!deck) {
    showNotice(DECK_GONE_TEXT, showDeckList);
    return;
  }
  renderDeck(view, deck, page, query);
}

function renderDeck(view, deck, page, query) {
  const guard = makeGuard();
  const back = () => showDeck(deck.id);
  const errorNode = el("p", { class: "error small" });
  const editArea = el("div", {});

  const learnButton = guardButton(guard, el("button", { type: "button" }, "📚 Учить эту колоду"));
  learnButton.addEventListener("click", () => learnDeck(deck));
  const menuButton = guardButton(guard, el("button", { type: "button", class: "secondary menu-button",
    "aria-label": "Ещё", "aria-expanded": "false" }, "⋯"));
  const rename = guardButton(guard, el("button", { type: "button", class: "secondary" }, "✍️ Переименовать"));
  const remove = guardButton(guard, el("button", { type: "button", class: "secondary danger" },
    "🗑 Удалить колоду"));
  const menu = el("div", { class: "menu", hidden: "" }, rename, remove);
  menuButton.addEventListener("click", () => {
    menu.hidden = !menu.hidden;
    menuButton.setAttribute("aria-expanded", String(!menu.hidden));
  });
  rename.addEventListener("click", () => {
    menu.hidden = true;
    const editor = inlineEditor(guard, {
      value: deck.name,
      placeholder: "Название колоды",
      maxLength: DECK_NAME_MAX,
      onCancel: () => editArea.replaceChildren(),
      onSubmit: (name, ed) => {
        if (!name) {
          ed.error.textContent = DECK_NAME_TEXT;
          return;
        }
        submitEdit(ed, view,
          () => api(`api/decks/${encodeURIComponent(deck.id)}`, { method: "PATCH", body: { name } }),
          back, deckNameErrorText);
      },
    });
    editArea.replaceChildren(editor.node);
    editor.input.focus();
  });
  remove.addEventListener("click", () => deleteDeck(view, deck, guard, errorNode));

  const nodes = [el("h1", {}, deck.name)];
  if (deck.chapter) nodes.push(el("p", { class: "muted small" }, deckCaption(deck.chapter)));
  nodes.push(
    el("p", { class: "muted small counters" }, deckCounters(deck)),
    el("div", { class: "deck-head" }, learnButton, menuButton),
    menu,
    editArea,
    errorNode,
  );
  // chapter.id is null-safe: the book's deletion leaves chapter null.
  if (deck.chapter && deck.chapter.id) {
    const chapterId = deck.chapter.id;
    nodes.push(el("button", { type: "button", class: "secondary chapter-button",
      onclick: () => showChapter(chapterId, back) }, "📖 Открыть главу"));
  }
  nodes.push(...deckWords(view, deck, page, query));
  show(...nodes);
}

function learnDeck(deck) {
  learn.decks = [];
  learn.deckId = deck.id;
  learn.fromDeck = deck.id;
  learn.fromFolder = null;
  showSides();
}

function deleteDeck(view, deck, guard, errorNode) {
  if (guard.busy) return;
  askConfirm(
    `Удалить колоду «${deck.name}»? Слова (${deck.notes}) и история повторений удалятся вместе с ней.`,
    () => {
      if (guard.busy || view !== navigation) return;
      setGuard(guard, true);
      errorNode.textContent = "";
      request(`api/decks/${encodeURIComponent(deck.id)}`, { method: "DELETE" })
        .then(() => {
          if (view === navigation) showDeckList();
        })
        .catch((error) => {
          if (view !== navigation) return;
          // Deleted already (another tap, another tab): the list shows that.
          if (isNotFound(error)) {
            showDeckList();
            return;
          }
          setGuard(guard, false);
          errorNode.textContent = errorText(error);
        });
    },
  );
}

// The deck's words, newest first, 50 at a time: the next page loads when the
// "Ещё" button under the list scrolls into view (or is tapped).
// The search in the deck asks /api/notes/search and keeps this deck's notes:
// it finds words not loaded yet, folds case the way the server does (ä,
// Cyrillic), and costs one request per pause in typing. It sees what the
// server's search returns (at most 50 over all decks), enough for one user.
function deckWords(view, deck, page, query) {
  // A word opened from here comes back to this deck with the search typed.
  const back = () => showDeck(deck.id, search.value);
  const list = el("ul", { class: "chapters words" });
  const found = el("ul", { class: "chapters words", hidden: "" });
  const status = el("p", { class: "muted small" });
  const more = el("button", { type: "button", class: "secondary more" }, "Ещё");
  const pager = { loaded: 0, total: page.total, loading: false };

  const append = (notes) => {
    for (const note of notes) list.append(noteItem(note, back, false));
    pager.loaded += notes.length;
    // An empty page means the deck shrank meanwhile: nothing more to ask.
    if (notes.length === 0) pager.total = pager.loaded;
    more.hidden = pager.loaded >= pager.total;
  };
  append(page.notes);
  if (pager.total === 0) status.textContent = "Слов пока нет.";

  let observer = null;
  const loadMore = () => {
    if (pager.loading || pager.loaded >= pager.total) return;
    pager.loading = true;
    more.disabled = true;
    more.textContent = "загружаю…";
    api(`api/decks/${encodeURIComponent(deck.id)}/notes?offset=${pager.loaded}&limit=${NOTES_PAGE}`)
      .then((data) => {
        if (view !== navigation) return;
        pager.total = data.total;
        append(data.notes);
        status.textContent = "";
      })
      .catch((error) => {
        if (view !== navigation) return;
        status.textContent = errorText(error);
      })
      .finally(() => {
        pager.loading = false;
        more.disabled = false;
        more.textContent = "Ещё";
        // Still in view after a short page: observe anew, which reports it.
        if (observer && !more.hidden && view === navigation) {
          observer.unobserve(more);
          observer.observe(more);
        }
      });
  };
  more.addEventListener("click", loadMore);
  if ("IntersectionObserver" in window) {
    observer = new IntersectionObserver((entries) => {
      // Another screen: the button left the page, which reports here too.
      if (view !== navigation) {
        observer.disconnect();
        return;
      }
      if (entries.some((entry) => entry.isIntersecting)) loadMore();
    }, { rootMargin: "200px" });
    observer.observe(more);
  }

  const search = searchField("Поиск в колоде", query);
  const runSearch = liveSearch(search, view, {
    results: (notes) => {
      const mine = notes.filter((note) => note.deck && note.deck.id === deck.id);
      found.replaceChildren(...mine.map((note) => noteItem(note, back, false)));
      found.hidden = false;
      list.hidden = true;
      more.hidden = true;
      status.textContent = mine.length ? "" : "В этой колоде не нашла.";
    },
    empty: () => {
      found.hidden = true;
      found.replaceChildren();
      list.hidden = false;
      more.hidden = pager.loaded >= pager.total;
      status.textContent = pager.total === 0 ? "Слов пока нет." : "";
    },
    error: (error) => {
      status.textContent = errorText(error);
    },
  });
  // Back from a word: the same query, asked again.
  if (search.value.trim()) runSearch();
  return [pager.total > 0 || search.value.trim() ? search : null, status, list, found, more].filter(Boolean);
}

// --- one word -----------------------------------------------------------------

// back: the deck or the search the word was opened from.
async function showNote(noteId, back) {
  const view = navigate(back);
  show(loading());
  let note;
  try {
    note = await api(`api/notes/${encodeURIComponent(noteId)}`);
  } catch (error) {
    if (view === navigation) showNotice(isNotFound(error) ? NOTE_GONE_TEXT : errorText(error), back);
    return;
  }
  if (view === navigation) renderNote(view, note, back);
}

// "🇫🇮→🇷🇺: следующее повторение 3 дек, повторений 5, забыто 1"; a form
// is named as in the learning (form_label), its key when the server sends
// none. Forms not opened yet are one line: "ещё не открыто: 7 форм".
function cardLines(cards, now) {
  const lines = [];
  let closed = 0;
  for (const card of cards) {
    if (card.type === "inflection" && card.status === "not_introduced") closed += 1;
    else lines.push(cardLine(card, now));
  }
  if (closed) lines.push(`🔤 ещё не открыто: ${closed} ${plural(closed, "форма", "формы", "форм")}`);
  return lines;
}

function cardLine(card, now) {
  const side = CARD_SIDE[card.type] || `🔤 ${card.form_label || card.form || "форма"}`;
  if (card.status === "not_introduced") return `${side}: ещё не открыта`;
  const parts = [];
  const due = card.due ? new Date(card.due) : null;
  if (due && !Number.isNaN(due.getTime())) {
    // Due by the end of today (the phone's day): "повторить сегодня".
    const endOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate() + 1);
    parts.push(due < endOfToday ? "повторить сегодня" : `следующее повторение ${shortDate(due, now)}`);
  }
  parts.push(`повторений ${card.reps || 0}`, `забыто ${card.lapses || 0}`);
  return `${side}: ${parts.join(", ")}`;
}

// Russian plural: 1 форма, 2 формы, 5 форм, 11 форм, 21 форма.
function plural(n, one, few, many) {
  const tens = n % 100;
  const units = n % 10;
  if (tens >= 11 && tens <= 14) return many;
  if (units === 1) return one;
  if (units >= 2 && units <= 4) return few;
  return many;
}

function shortDate(date, now) {
  const text = `${date.getDate()} ${MONTHS[date.getMonth()]}`;
  return date.getFullYear() === now.getFullYear() ? text : `${text} ${date.getFullYear()}`;
}

function noteEditErrorText(error, value) {
  // The bot's text for the same clash (bot/edit.py _clash_reply), with the
  // lemma the server made of the input when it says so.
  if (isConflict(error, "duplicate")) {
    const lemma = error.body && typeof error.body.lemma === "string" && error.body.lemma ? error.body.lemma : value;
    return `«${lemma}» уже есть в этой колоде отдельной карточкой - сначала удали одну из них.`;
  }
  if (error instanceof ApiError && error.status === 503 && error.reason === "no_openai") {
    return "Слово сейчас не поменять: формы пересчитывает OpenAI, а он не подключён.";
  }
  if (error instanceof ApiError && error.status === 502) {
    return "OpenAI не ответил, слово не изменилось. Попробуй ещё раз.";
  }
  if (isNotFound(error)) return NOTE_GONE_TEXT;
  // An empty value is caught before the request; the server's 400 is the rest.
  if (error instanceof ApiError && error.status === 400) return EMPTY_VALUE_TEXT;
  return errorText(error);
}

function renderNote(view, note, back) {
  const guard = makeGuard();
  const reopen = () => showNote(note.id, back);
  const speakError = el("p", { class: "muted small" });
  const copyStatus = el("p", { class: "muted small copy-status" });
  const speakButton = (what, label) => {
    const button = el("button", { type: "button", class: "speak", "aria-label": label }, "🔊");
    button.addEventListener("click", () =>
      playSound(button, speakError, (signal) =>
        request(`api/notes/${encodeURIComponent(note.id)}/tts`, { body: { what }, signal })));
    return button;
  };

  // ✍️ right of the lemma and of the translation (П8, 8.2): a tap on it or
  // on the text itself opens the field in the text's place. 🔊 is its own
  // button and opens nothing.
  const errorNode = el("p", { class: "error small" });
  const editArea = el("div", {});
  // open: closes the field that is open; aside: what the field takes over
  // from (the move's deck choice).
  const edits = { open: null, aside: () => editArea.replaceChildren() };
  const lemmaRow = editableRow(view, guard, edits, errorNode, {
    cls: "word-head",
    text: el("h1", { lang: "fi" }, note.lemma),
    label: "Изменить слово",
    after: [speakButton("lemma", "Произнести слово"),
      copyButton(() => note.lemma, copyStatus, "Копировать слово")],
    field: "lemma",
    value: note.lemma,
    placeholder: "Слово по-фински",
    note,
    reopen,
  });
  const translationRow = editableRow(view, guard, edits, errorNode, {
    cls: "translation-line",
    text: el("p", { class: "translation" }, note.translation_ru),
    label: "Изменить перевод",
    field: "translation_ru",
    value: note.translation_ru,
    placeholder: "Перевод",
    note,
    reopen,
  });
  const nodes = [lemmaRow];
  if (note.pos) nodes.push(el("p", { class: "muted small" }, note.pos));
  if (note.puhekieli) {
    nodes.push(el("p", { class: "muted small" }, "разговорное: ", el("span", { lang: "fi" }, note.puhekieli)));
  }
  nodes.push(translationRow);
  // A phrase (П10): set or as in the text; old notes say neither (null).
  if (note.kind === "pattern" && typeof note.is_idiom === "boolean") {
    nodes.push(el("p", { class: "muted small" }, phraseKindText(note.is_idiom)));
  }
  if (note.example_fi) {
    nodes.push(el("div", { class: "example-line" },
      el("p", { lang: "fi" }, note.example_fi), speakButton("example", "Произнести пример"),
      copyButton(() => note.example_fi, copyStatus, "Копировать пример")));
  }
  if (note.example_ru) nodes.push(el("p", { class: "muted" }, note.example_ru));
  nodes.push(speakError, copyStatus);

  // A phrase (kind "pattern", П9) has no forms: its breakdown and note
  // instead (П10), when it has them.
  const words = note.kind === "pattern" ? phraseWords(note.words) : [];
  if (words.length) nodes.push(el("h2", {}, "Разбор"), breakdownList(words));
  const noteRu = note.kind === "pattern" ? noteLine(note.note_ru) : null;
  if (noteRu) nodes.push(noteRu);
  const forms = note.kind !== "pattern" && note.forms_verified && note.forms ? Object.entries(note.forms) : [];
  if (forms.length) {
    nodes.push(el("h2", {}, "Формы"), el("ul", { class: "forms" },
      ...forms.map(([key, form]) => el("li", {}, el("span", { class: "muted" }, key), " ",
        el("span", { lang: "fi" }, form)))));
  }

  const deckLine = el("p", { class: "muted small" }, note.deck ? `🗂 ${note.deck.name}` : "🗂 без колоды");
  if (note.deck && note.deck.chapter) deckLine.append(el("br"), deckCaption(note.deck.chapter));
  nodes.push(deckLine);
  // The chapter deck's way into its chapter; back comes to this word.
  if (note.deck && note.deck.chapter && note.deck.chapter.id) {
    const chapterId = note.deck.chapter.id;
    nodes.push(el("button", { type: "button", class: "secondary chapter-button",
      onclick: () => showChapter(chapterId, reopen) }, "📖 Открыть главу"));
  }

  const cards = note.cards || [];
  nodes.push(el("h2", {}, "Карточки"), cards.length
    ? el("ul", { class: "card-states" }, ...cardLines(cards, new Date()).map((line) => el("li", {}, line)))
    : el("p", { class: "muted small" }, "Карточек нет."));

  const action = (label, onTap, cls = "secondary") => {
    const button = guardButton(guard, el("button", { type: "button", class: cls }, label));
    button.addEventListener("click", () => {
      if (!guard.busy) onTap();
    });
    return button;
  };
  nodes.push(
    el("div", { class: "word-actions" },
      action("📂 Перенести", () => {
        if (edits.open) edits.open();
        pickTargetDeck(view, note, guard, editArea, errorNode, reopen);
      }),
      action("🗑 Удалить", () => deleteNote(view, note, guard, errorNode, back), "secondary danger")),
    editArea,
    errorNode,
  );
  show(el("div", { class: "word" }, ...nodes));
}

// A line of the word screen that edits in place: the text, ✍️ right of it
// (and after it a node or a list, e.g. the lemma's 🔊 and 📋). A tap on ✍️
// or on the text puts inlineEditor in the line's place: Enter or "Сохранить" saves, Esc or
// "Отмена" brings the text back. One field at a time: edits.open closes the
// one that is open. Errors (and the lemma's "…" while the model works) are
// under the field.
function editableRow(view, guard, edits, errorNode, row) {
  const { cls, text, label, after, field, value, placeholder, note, reopen } = row;
  const line = el("div", { class: `editable ${cls}` });
  const pen = guardButton(guard, el("button", { type: "button", class: "edit-pen", "aria-label": label }, "✍️"));
  const showText = () => line.replaceChildren(text, pen, ...[].concat(after || []));
  const close = () => {
    if (edits.open === close) edits.open = null;
    showText();
  };
  const open = () => {
    if (guard.busy) return;
    if (edits.open) edits.open();
    edits.aside();
    errorNode.textContent = "";
    const editor = inlineEditor(guard, {
      value,
      placeholder,
      onCancel: close,
      onSubmit: (input, ed) => {
        if (!input) {
          ed.error.textContent = EMPTY_VALUE_TEXT;
          return;
        }
        if (input === value) {
          close();
          return;
        }
        // The lemma may be an LLM call (the forms): "…" until it answers.
        submitEdit(ed, view,
          () => api(`api/notes/${encodeURIComponent(note.id)}`, { method: "PATCH", body: { [field]: input } }),
          reopen, (error) => noteEditErrorText(error, input));
      },
    });
    edits.open = close;
    line.replaceChildren(editor.node);
    editor.input.focus();
  };
  pen.addEventListener("click", open);
  text.classList.add("edit-text");
  text.addEventListener("click", open);
  showText();
  return line;
}

// "📂 Перенести": the decks as buttons, this word's deck among them marked.
function pickTargetDeck(view, note, guard, editArea, errorNode, reopen) {
  setGuard(guard, true);
  errorNode.textContent = "";
  editArea.replaceChildren(loading());
  api("api/decks")
    .then((data) => {
      if (view !== navigation) return;
      setGuard(guard, false);
      const current = note.deck ? note.deck.id : null;
      const buttons = data.decks.map((deck) => {
        const here = deck.id === current;
        const button = el("button", { type: "button", class: "secondary" },
          here ? `${deck.name} (сейчас здесь)` : deck.name);
        if (here) button.disabled = true;
        else guardButton(guard, button);
        button.addEventListener("click", () => moveNote(view, note, deck, guard, errorNode, reopen));
        return button;
      });
      const cancel = guardButton(guard, el("button", { type: "button", class: "secondary" }, "Отмена"));
      cancel.addEventListener("click", () => {
        if (!guard.busy) editArea.replaceChildren();
      });
      editArea.replaceChildren(el("h2", {}, "В какую колоду?"), el("div", { class: "choices" }, ...buttons, cancel));
    })
    .catch((error) => {
      if (view !== navigation) return;
      setGuard(guard, false);
      editArea.replaceChildren();
      errorNode.textContent = errorText(error);
    });
}

function moveNote(view, note, deck, guard, errorNode, reopen) {
  if (guard.busy) return;
  setGuard(guard, true);
  errorNode.textContent = "";
  api(`api/notes/${encodeURIComponent(note.id)}/move`, { body: { deck_id: deck.id } })
    .then(() => {
      if (view === navigation) reopen();
    })
    .catch((error) => {
      if (view !== navigation) return;
      setGuard(guard, false);
      if (isConflict(error, "duplicate_in_target")) {
        errorNode.textContent = `В колоде «${deck.name}» это слово уже есть.`;
      } else if (isNotFound(error)) {
        errorNode.textContent = "Слово или колода уже удалены.";
      } else {
        errorNode.textContent = errorText(error);
      }
    });
}

function deleteNote(view, note, guard, errorNode, back) {
  if (guard.busy) return;
  askConfirm(`Удалить «${note.lemma}» со всеми карточками и историей повторений?`, () => {
    if (guard.busy || view !== navigation) return;
    setGuard(guard, true);
    errorNode.textContent = "";
    request(`api/notes/${encodeURIComponent(note.id)}`, { method: "DELETE" })
      .then(() => {
        if (view === navigation) back();
      })
      .catch((error) => {
        if (view !== navigation) return;
        // A second delete (double tap, another tab) finds nothing: 404.
        if (isNotFound(error)) {
          showNotice(NOTE_GONE_TEXT, back);
          return;
        }
        setGuard(guard, false);
        errorNode.textContent = errorText(error);
      });
  });
}

// web.telegram.org on a desktop: ← Forgot, → Remember, space flips.
document.addEventListener("keydown", (event) => {
  const ui = cardView;
  if (!ui || event.repeat || event.altKey || event.ctrlKey || event.metaKey) return;
  // Space or Enter on a focused button presses that button.
  if (event.target instanceof Element && event.target.closest("button")) return;
  if (event.key === " ") {
    event.preventDefault();
    flip(ui);
  } else if (event.key === "ArrowLeft" && ui.revealed) {
    event.preventDefault();
    rate(ui, RATING.again);
  } else if (event.key === "ArrowRight" && ui.revealed) {
    event.preventDefault();
    rate(ui, RATING.good);
  }
});

// --- ?debug=touch (П9) --------------------------------------------------------
// The last 20 touch and pointer events over the page (type, target,
// coordinates, defaultPrevented), plus the gesture's own notes: if the drag
// does not work on some phone, a screenshot shows why. Listened to on the
// window, passive, after the page's own handlers: defaultPrevented is
// already set by then. Styled by class (the CSP allows no inline style
// attributes to be relied on).
const DEBUG_LINES = 20;
const DEBUG_EVENTS = [
  "touchstart", "touchmove", "touchend", "touchcancel",
  "pointerdown", "pointermove", "pointerup", "pointercancel", "contextmenu",
];
let debugLog = null;

function debugNote(line) {
  if (debugLog) debugLog(line);
}

function describeTarget(target) {
  if (!(target instanceof Element)) return String(target && target.nodeName);
  let text = target.tagName.toLowerCase();
  if (target.classList.length) text += "." + Array.from(target.classList).join(".");
  if (target.dataset && target.dataset.i !== undefined) text += `[${target.dataset.i}]`;
  return text;
}

function startTouchDebug() {
  const box = el("div", { class: "debug-touch", "aria-hidden": "true" });
  const lines = [];
  let last = null;
  const draw = () => box.replaceChildren(...lines.map((text) => el("div", {}, text)));
  const push = (line) => {
    lines.push(line);
    while (lines.length > DEBUG_LINES) lines.shift();
    draw();
  };
  debugLog = (line) => {
    last = null;
    push(line);
  };
  const onEvent = (event) => {
    const point = event.changedTouches && event.changedTouches[0] ? event.changedTouches[0] : event;
    const where = `${Math.round(point.clientX || 0)},${Math.round(point.clientY || 0)}`;
    const line = `${event.type} ${describeTarget(event.target)} ${where}` +
      `${event.pointerType ? " " + event.pointerType : ""}${event.defaultPrevented ? " prevented" : ""}`;
    // A run of moves is one line with a count, so the starts stay in view.
    if (last && last.type === event.type && /move$/.test(event.type)) {
      last.count += 1;
      lines[lines.length - 1] = `${line} ×${last.count}`;
      draw();
      return;
    }
    last = { type: event.type, count: 1 };
    push(line);
  };
  for (const type of DEBUG_EVENTS) window.addEventListener(type, onEvent, { passive: true });
  document.body.append(box);
  push("debug=touch");
}

if (tg) {
  tg.ready();
  tg.expand();
}
// reader_url?screen=learn opens the learning screens, ?screen=decks the
// decks, ?screen=search the search (the bot's /delete). A query parameter,
// not the hash: Telegram keeps tgWebAppData there.
// П11: ?screen=texts the folders (&folder=<id> one folder), ?screen=text&id=
// a text, ?screen=text-edit&id= its edit screen (for Т3). The old
// ?screen=books (and no screen) is the texts tab.
// ?screen=search&q=hakea (the bot's /delete hakea) types q into the field
// and searches at once.
const params = new URLSearchParams(window.location.search);
const screen = params.get("screen");
if (params.get("debug") === "touch") startTouchDebug();
if (!tg || !tg.initData) show(el("p", { class: "muted" }, OPEN_FROM_BOT));
else if (screen === "learn") showLearn();
else if (screen === "decks") showDeckList();
else if (screen === "search") showSearch(params.get("q") || "");
else if (screen === "text" && params.get("id")) openTextById(params.get("id"));
else if (screen === "text-edit" && params.get("id")) showTextEdit(params.get("id"), showTexts);
else if (screen === "texts" && params.get("folder")) showFolder(params.get("folder"));
else showTexts();
