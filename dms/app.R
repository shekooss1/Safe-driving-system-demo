# Driver Monitoring System - Shiny screen
# Put this file in the  dms/  folder (next to app.py), replacing the old app.R.
# Run from the project root:  shiny::runApp("dms")
# Needs: install.packages(c("shiny","bslib","DT","RcppTOML","processx","httr2"))
library(shiny); library(bslib); library(DT); library(RcppTOML); library(processx)
library(httr2)

# ------------------------------------------------------------------ setup ----
find_root <- function() {
  starts <- c(Sys.getenv("DMS_ROOT", ""), getwd())
  for (s in starts[nzchar(starts)]) {
    d <- normalizePath(s, winslash = "/", mustWork = FALSE)
    for (k in 0:4) {
      if (file.exists(file.path(d, "config", "settings.toml"))) return(d)
      parent <- dirname(d)
      if (identical(parent, d)) break
      d <- parent
    }
  }
  stop("Cannot find config/settings.toml. Start with shiny::runApp('dms') from the ",
       "project root, or set the DMS_ROOT environment variable.")
}

find_python <- function(root) {
  env <- Sys.getenv("DMS_PYTHON", "")
  if (nzchar(env)) return(env)
  venvs <- c(file.path(root, ".venv", "Scripts", "python.exe"),
             file.path(root, ".venv", "bin", "python"),
             file.path(root, "venv",  "Scripts", "python.exe"),
             file.path(root, "venv",  "bin", "python"))
  hit <- venvs[file.exists(venvs)]
  if (length(hit)) return(normalizePath(hit[1], winslash = "/"))
  for (nm in c("python", "python3", "py")) {
    p <- Sys.which(nm)
    if (nzchar(p)) return(unname(p))
  }
  "python"
}

ROOT_DIR <- find_root()
if (!file.exists(file.path(ROOT_DIR, "dms", "__main__.py")))
  stop("Python package not found: ", file.path(ROOT_DIR, "dms", "__main__.py"))

cfg      <- parseToml(file.path(ROOT_DIR, "config", "settings.toml"))
LOG_DIR  <- file.path(ROOT_DIR, cfg$log$dir)
LIVE_DIR <- file.path(dirname(LOG_DIR), "live")
STOP_FILE <- file.path(LIVE_DIR, "stop")
PYTHON   <- find_python(ROOT_DIR)
CAM_DEFAULT <- if (is.numeric(cfg$input$source)) cfg$input$source else 0
BEEP_DEFAULT <- isTRUE(cfg$alerts$beep)
API_PORT <- as.integer(Sys.getenv("DMS_API_PORT", "8765"))
API_URL <- paste0("http://127.0.0.1:", API_PORT)
API_LOG <- file.path(LOG_DIR, "backend.out")
API_PROCESS <- NULL
API_OWNED <- FALSE

options(shiny.maxRequestSize = 2000 * 1024^2)  # allow big video uploads
dir.create(LOG_DIR,  recursive = TRUE, showWarnings = FALSE)
dir.create(LIVE_DIR, recursive = TRUE, showWarnings = FALSE)
addResourcePath("live", LIVE_DIR)

api_request <- function(path, method="GET", body=NULL, token=NULL, timeout=15) {
  req <- httr2::request(paste0(API_URL,path))
  if (!is.null(body)) {
    req <- httr2::req_method(req,method)
    req <- httr2::req_body_json(req,body)
  }
  if (!is.null(token) && nzchar(token))
    req <- httr2::req_headers(req,Authorization=paste("Bearer",token))
  req <- httr2::req_timeout(req,seconds=timeout)
  req <- httr2::req_error(req,is_error=function(resp) FALSE)
  resp <- httr2::req_perform(req)
  content <- tryCatch(httr2::resp_body_json(resp,simplifyVector=TRUE),
                      error=function(e) list(detail=httr2::resp_body_string(resp)))
  list(status=httr2::resp_status(resp),data=content)
}

api_error_message <- function(result) {
  detail <- result$data$detail
  if (is.null(detail)) return(paste("HTTP",result$status))
  if (is.data.frame(detail) && "msg" %in% names(detail))
    return(paste(detail$msg,collapse="; "))
  if (is.list(detail)) {
    parts <- vapply(detail,function(x) {
      if (is.list(x) && !is.null(x$msg)) as.character(x$msg)
      else paste(unlist(x),collapse=" ")
    },character(1))
    return(paste(parts,collapse="; "))
  }
  paste(as.character(detail),collapse="; ")
}

backend_info <- function() {
  x <- tryCatch(api_request("/api/health",timeout=1),error=function(e) NULL)
  if (is.null(x) || x$status!=200 || !identical(x$data$service,"safe-driving-system")) return(NULL)
  x$data
}
backend_ready <- function() {
  i <- backend_info()
  !is.null(i) && identical(as.integer(i$api_version), 4L)
}
if (!is.null(backend_info()) && !backend_ready())
  stop("An OLDER backend is still running on port ", API_PORT, ". Close it first ",
       "(PowerShell: Get-Process python | Stop-Process) and start the app again.")

if (!backend_ready()) {
  API_PROCESS <- tryCatch(process$new(PYTHON,c("-m","dms.backend"),wd=ROOT_DIR,
                                     stdout=API_LOG,stderr="2>&1",cleanup=TRUE),
                          error=function(e) NULL)
  ready <- FALSE
  if (!is.null(API_PROCESS)) {
    for (attempt in seq_len(60)) {
      Sys.sleep(0.25)
      if (backend_ready()) { ready <- TRUE; API_OWNED <- TRUE; break }
      if (!API_PROCESS$is_alive()) break
    }
  }
  if (!ready) {
    details <- if(file.exists(API_LOG)) paste(tail(readLines(API_LOG,warn=FALSE),12),collapse="\n") else ""
    stop("Could not start the local FastAPI backend. Install requirements-backend.txt in the project Python environment. ",details)
  }
}

# ---------------------------------------------------------------- helpers ----
num <- function(x) suppressWarnings(as.numeric(x))

# 125 -> "2 min 05 s"
fmt_dur <- function(s) {
  s <- suppressWarnings(as.integer(round(as.numeric(s))))
  if (length(s) != 1 || is.na(s)) return("-")
  if (s < 60L) sprintf("%d s", s) else sprintf("%d min %02d s", s %/% 60L, s %% 60L)
}

# GET a list of rows from the API as a data.frame (NULL when empty / failed)
api_df <- function(path, key, token) {
  x <- tryCatch(api_request(path, token = token, timeout = 20), error = function(e) NULL)
  if (is.null(x) || x$status != 200) return(NULL)
  d <- x$data[[key]]
  if (is.data.frame(d) && nrow(d)) d else NULL
}

# LOCAL FIX: Drinking added (project requirement).
CLASSES   <- c("Normal", "Drowsy", "Distracted", "Phone", "Drinking", "Eating", "No data")
RISKY     <- c("Drowsy", "Distracted", "Phone", "Drinking", "Eating")
CLASS_COL <- c(Normal = "#2f9e8f", Drowsy = "#e74c3c", Distracted = "#f39c12",
               Phone = "#3498db", Drinking = "#1abc9c", Eating = "#9b59b6", `No data` = "grey50")

# Turn the behavior text saved in the database into one of the project's classes.
classify <- function(b) {
  b <- as.character(b)
  out <- rep("Normal", length(b))
  # LOCAL FIX: "no face" first, so "NO FACE - LOOK AWAY" (a lost face that raised the
  # look-away alarm) ends up Distracted instead of "No data".
  out[grepl("calibrating|no face", b, ignore.case = TRUE)] <- "No data"
  out[grepl("drowsy", b, ignore.case = TRUE)] <- "Drowsy"
  out[grepl("eating", b, ignore.case = TRUE)] <- "Eating"
  out[grepl("drinking", b, ignore.case = TRUE)] <- "Drinking"
  out[grepl("phone", b, ignore.case = TRUE)] <- "Phone"
  out[grepl("look away", b, ignore.case = TRUE)] <- "Distracted"
  factor(out, levels = CLASSES)
}

# Consecutive seconds of the same risky behavior = one episode.
episode_table <- function(ev) {
  if (is.null(ev) || !nrow(ev)) return(NULL)
  out <- list()
  for (sid in unique(ev$session_id)) {
    d <- ev[ev$session_id == sid, , drop = FALSE]
    r <- rle(as.character(d$cls))
    for (cl in RISKY) {
      v <- r$lengths[r$values == cl]
      out[[length(out) + 1]] <- data.frame(
        Session = paste0("#", d$seq[1]), Behavior = cl, Episodes = length(v),
        Seconds = sum(v), Longest_s = if (length(v)) max(v) else 0L,
        stringsAsFactors = FALSE)
    }
  }
  do.call(rbind, out)
}

label_map <- function(x) {
  k <- tolower(trimws(as.character(x)))
  out <- rep(NA_character_, length(k))
  out[k %in% "normal"] <- "Normal"
  out[k %in% c("drowsy", "drowsiness")] <- "Drowsy"
  out[k %in% c("distracted", "distraction", "look away", "looking away")] <- "Distracted"
  out[k %in% c("phone", "using phone", "phone use")] <- "Phone"
  out[k %in% c("drinking", "drink")] <- "Drinking"
  out[k %in% "eating"] <- "Eating"
  out
}

# LOCAL FIX: score detections against labels the agreed way (project-memory.md, [eval] settings):
#  - edge_drop: seconds within edge_drop_s of an act's start or end are not scored (label timing
#    is never exact there);
#  - hit window: a labeled second counts as a hit if the app gave that class anywhere within
#    +-hit_window_s; otherwise the app's own class at that second is used.
# Returns data.frame(second, truth, pred) of the scored seconds.
score_labels <- function(ev_second, ev_cls, lab_second, lab_truth, hit_window_s, edge_drop_s) {
  o <- order(lab_second); lab_second <- lab_second[o]; lab_truth <- lab_truth[o]
  keep <- rep(TRUE, length(lab_second))
  if (edge_drop_s > 0 && length(lab_second)) {
    r <- rle(lab_truth); ends <- cumsum(r$lengths); starts <- ends - r$lengths + 1
    for (k in seq_along(starts)) {
      run_s <- lab_second[starts[k]:ends[k]]
      near_edge <- run_s - lab_second[starts[k]] < edge_drop_s | lab_second[ends[k]] - run_s < edge_drop_s
      keep[starts[k]:ends[k]] <- !near_edge
    }
  }
  lab_second <- lab_second[keep]; lab_truth <- lab_truth[keep]
  ev_cls <- as.character(ev_cls)
  pred <- vapply(seq_along(lab_second), function(k) {
    s <- lab_second[k]
    at <- ev_cls[ev_second == s]
    if (!length(at)) return(NA_character_)               # app saved nothing for that second
    near <- ev_cls[abs(ev_second - s) <= hit_window_s]
    if (lab_truth[k] %in% near) lab_truth[k] else at[1]
  }, "")
  ok <- !is.na(pred)
  data.frame(second = lab_second[ok], truth = lab_truth[ok], pred = pred[ok], stringsAsFactors = FALSE)
}

plot_par <- function(...) par(bg = NA, fg = "grey70", col.axis = "grey70",
                              col.lab = "grey70", col.main = "grey85", ...)
msg_plot <- function(txt) {
  par(mar = c(0, 0, 0, 0), bg = NA)
  plot.new()
  text(0.5, 0.5, txt, col = "grey70")
}

# horizontal bar chart: % of monitored seconds spent in each behavior class
share_plot <- function(ev) {
  if (is.null(ev) || !nrow(ev)) return(msg_plot("No recorded data yet."))
  tb <- table(ev$cls)
  pct <- 100 * as.numeric(tb) / sum(tb)
  names(pct) <- names(tb)
  plot_par(mar = c(4, 7, 1, 3))
  b <- barplot(pct, horiz = TRUE, las = 1, col = CLASS_COL[names(pct)], border = NA,
               xlab = "% of monitored seconds", xlim = c(0, max(10, max(pct) * 1.2)))
  text(pct, b, sprintf("%.1f%%", pct), pos = 4, col = "grey85", xpd = NA)
}

# Browser side: flicker-free live frame, alarm beep, and GPS location watcher.
JS <- "
$(function () {
  // LOCAL FIX: status bar as page text (sharp at any size), updated with its picture
  function setBar(b) {
    var el = document.getElementById('live_bar');
    if (!el) return;
    if (!b || !b.state) { el.style.display = 'none'; return; }
    el.className = 'live-bar' + (b.warn ? ' warn' : '');
    el.querySelector('.st').textContent = b.state;
    el.querySelector('.dt').textContent = b.details || '';
    el.querySelector('.ft').textContent = b.features || '';
    el.style.display = 'block';
  }
  Shiny.addCustomMessageHandler('frame', function (m) {
    var img = document.getElementById('live_img');
    if (!img) return;
    if (!m.src) { img.style.display = 'none'; img.removeAttribute('src'); setBar(null); return; }
    var pre = new Image();
    pre.onload = function () { img.src = m.src; img.style.display = 'block'; setBar(m.bar); };
    pre.src = m.src;
  });
  var ac = null;
  function audio() {
    if (!ac) { var C = window.AudioContext || window.webkitAudioContext; if (C) ac = new C(); }
    if (ac && ac.state === 'suspended') ac.resume();
    return ac;
  }
  document.addEventListener('click', audio);   // browsers need one click to allow sound
  var playing = [];   // LOCAL FIX: sounds of the current beep, so it can be cut off
  Shiny.addCustomMessageHandler('beep_stop', function (m) {
    playing.forEach(function (o) { try { o.stop(); } catch (e) {} });
    playing = [];
  });
  Shiny.addCustomMessageHandler('beep', function (m) {
    var a = audio(); if (!a) return;
    var t = a.currentTime;
    playing = [];
    [0, 0.3].forEach(function (off) {
      var o = a.createOscillator(), g = a.createGain();
      playing.push(o);
      o.type = 'square'; o.frequency.value = 880;
      g.gain.setValueAtTime(0.0001, t + off);
      g.gain.exponentialRampToValueAtTime(0.25, t + off + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, t + off + 0.22);
      o.connect(g); g.connect(a.destination); o.start(t + off); o.stop(t + off + 0.25);
    });
  });
  var geoWatch = null;
  Shiny.addCustomMessageHandler('geo_start', function (m) {
    if (geoWatch !== null) return;
    if (!navigator.geolocation) {
      Shiny.setInputValue('geo_error', 'not supported by this browser', {priority: 'event'});
      return;
    }
    geoWatch = navigator.geolocation.watchPosition(function (p) {
      Shiny.setInputValue('geo', {lat: p.coords.latitude, lon: p.coords.longitude,
                                  acc: p.coords.accuracy, nonce: Math.random()}, {priority: 'event'});
    }, function (e) {
      Shiny.setInputValue('geo_error', e.message, {priority: 'event'});
    }, {enableHighAccuracy: true, maximumAge: 30000, timeout: 30000});
  });
  // LOCAL FIX: face capture in the browser for login / create account / update face (as in DMS v4).
  // The camera is released right after the snapshots, so monitoring can use it.
  var faceStream = null;
  function faceText(t) { document.querySelectorAll('.face-msg').forEach(function (m) { m.textContent = t; }); }
  function faceStop() {
    if (faceStream) { faceStream.getTracks().forEach(function (t) { t.stop(); }); faceStream = null; }
    document.querySelectorAll('.face-box video').forEach(function (v) { v.srcObject = null; });
  }
  async function faceOpen(id) {
    var v = document.getElementById(id);
    if (!v) throw new Error('no video');
    if (!faceStream) faceStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    v.srcObject = faceStream;
    await v.play();
    return v;
  }
  var CAM_ERR = 'The camera could not start. Allow camera access, and stop monitoring if it is using the camera.';
  $(document).on('click', '.face-on', function () {
    faceOpen(this.dataset.video).then(function () { faceText('Camera on - centre your face'); })
      .catch(function () { faceText('Camera off'); Shiny.setInputValue('face_cap_error', CAM_ERR, { priority: 'event' }); });
  });
  $(document).on('hidden.bs.modal', faceStop);
  Shiny.addCustomMessageHandler('face_msg', function (m) { faceText(m.text); });
  Shiny.addCustomMessageHandler('face_capture', async function (m) {
    var steps = [].concat(m.steps || []);
    function cap(t) { return t.charAt(0).toUpperCase() + t.slice(1); }
    // LOCAL FIX: show both steps for m.read_s seconds (countdown) BEFORE the camera records,
    // so the driver can read them first.
    var el = document.getElementById(m.video);
    if (el && m.read_s > 0 && steps.length) {
      var cue = document.createElement('div');
      cue.className = 'face-cue';
      el.parentNode.appendChild(cue);
      faceText('Get ready...');
      for (var s = Math.round(m.read_s); s > 0; s--) {
        cue.innerHTML = '';
        var h = document.createElement('div'); h.className = 'face-cue-title'; h.textContent = 'Get ready - recording lasts ' + Math.round(m.seconds) + ' s. Do these two movements, slowly:';
        var ol = document.createElement('ol');
        steps.forEach(function (t) { var li = document.createElement('li'); li.textContent = cap(t); ol.appendChild(li); });
        var b = document.createElement('div'); b.textContent = 'Look straight at the camera first and between the movements. Blink normally, a few times.';
        var n0 = document.createElement('div'); n0.className = 'face-cue-count';
        n0.textContent = 'Recording starts in ' + s + ' s';
        cue.append(h, ol, b, n0);
        await new Promise(function (r) { setTimeout(r, 1000); });
      }
      cue.remove();
    }
    var v;
    try { v = await faceOpen(m.video); } catch (e) {
      Shiny.setInputValue('face_cap_error', CAM_ERR, { priority: 'event' });
      return;
    }
    var box = v.parentNode;
    box.classList.add('capturing');
    // LOCAL FIX: two movements in order; step 1 shows for the first half, step 2 for the second
    function say(k, left) {
      if (!steps.length) { faceText('Look at the camera and hold still. (' + left + ' s left)'); return; }
      var t = steps[k];
      faceText('Step ' + (k + 1) + ' of ' + Math.max(steps.length, 1) + ': ' + t.charAt(0).toUpperCase() +
               t.slice(1) + '. Blink normally. (' + left + ' s left)');
    }
    say(0, Math.round(m.seconds));
    await new Promise(function (r) { setTimeout(r, 250); });   // let the camera settle
    var c = document.createElement('canvas');
    c.width = v.videoWidth || 640; c.height = v.videoHeight || 480;   // full size: far faces stay sharp
    var frames = [], n = Math.round(m.seconds * 10), t0 = performance.now();
    for (var i = 0; i < n; i++) {
      if (i % 10 === 0) say(steps.length > 1 && i >= Math.round(n / 2) ? 1 : 0, Math.ceil((n - i) / 10));
      c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
      frames.push(c.toDataURL('image/jpeg', 0.75));
      // keep to the clock (one shot per 0.1 s), so saving a shot does not make the capture longer
      var wait = t0 + (i + 1) * 100 - performance.now();
      await new Promise(function (r) { setTimeout(r, Math.max(0, wait)); });
    }
    faceStop();
    box.classList.remove('capturing');
    faceText('Face captured - checking...');
    Shiny.setInputValue('face_cap', { purpose: m.purpose, frames: frames, nonce: Math.random() }, { priority: 'event' });
  });
  // LOCAL FIX: full screen for the live video (button or double-click; Esc leaves)
  function fsElement() { return document.fullscreenElement || document.webkitFullscreenElement; }
  function toggleFs() {
    var box = document.getElementById('live_box');
    if (!box) return;
    if (fsElement()) {
      (document.exitFullscreen || document.webkitExitFullscreen).call(document);
    } else {
      (box.requestFullscreen || box.webkitRequestFullscreen).call(box);
    }
  }
  $(document).on('click', '#fs_btn', function (e) { e.stopPropagation(); toggleFs(); });
  $(document).on('dblclick', '#live_box', toggleFs);
  function fsLabel() {
    var b = document.getElementById('fs_btn');
    if (b) b.textContent = fsElement() ? '\\u2715 Exit full screen' : '\\u26F6 Full screen';
  }
  document.addEventListener('fullscreenchange', fsLabel);
  document.addEventListener('webkitfullscreenchange', fsLabel);
});
"
CSS <- "
.frame-box{position:relative;width:100%;aspect-ratio:16/9;background:#111;border-radius:8px;overflow:hidden}
.frame-box img{width:100%;height:100%;object-fit:contain;display:none}
.frame-msg{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
           color:#aaa;text-align:center;padding:1rem;pointer-events:none}
.log-tail{max-height:160px;overflow:auto;font-size:.8rem;text-align:left;margin:.5rem 0 0}
.fs-btn{position:absolute;top:8px;right:8px;z-index:2;border:0;border-radius:6px;padding:4px 10px;
        background:rgba(0,0,0,.55);color:#eee;font-size:.85rem;cursor:pointer;opacity:.75}
.fs-btn:hover{opacity:1}
.live-bar{position:absolute;top:0;left:0;right:0;z-index:1;display:none;padding:.4rem .75rem;
          background:rgba(18,18,18,.88);line-height:1.3;pointer-events:none}
.live-bar .st{font-weight:700;font-size:1.05rem;color:#22dd22}
.live-bar.warn .st{color:#ff3b3b}
.live-bar .dt{font-size:.85rem;color:#f5f5f5}
.live-bar .ft{font-size:.75rem;color:#b4d2dc}
.frame-box:fullscreen .live-bar{padding:.8rem 1.4rem}
.frame-box:fullscreen .live-bar .st{font-size:2.2rem}
.frame-box:fullscreen .live-bar .dt{font-size:1.5rem}
.frame-box:fullscreen .live-bar .ft{font-size:1.1rem}
.face-box{position:relative;width:100%;aspect-ratio:4/3;background:#111;border-radius:8px;overflow:hidden}
.face-box video{width:100%;height:100%;object-fit:cover;transform:scaleX(-1)}
.face-box.capturing{outline:3px solid #0dcaf0}
.face-cue{position:absolute;inset:0;z-index:1;display:flex;flex-direction:column;justify-content:center;
          padding:1rem 1.25rem;background:rgba(0,0,0,.82);color:#fff;font-size:1rem;line-height:1.4}
.face-cue ol{margin:.4rem 0 .4rem 1.1rem;padding:0;font-size:1.1rem;font-weight:600}
.face-cue-title{font-size:1.15rem;font-weight:700;color:#0dcaf0}
.face-cue-count{margin-top:.6rem;color:#ffc107;font-weight:600}
.face-msg{position:absolute;left:0;right:0;bottom:0;padding:.35rem .6rem;background:rgba(0,0,0,.6);
          color:#eee;font-size:.85rem;text-align:center}
.frame-box:fullscreen{width:100vw;height:100vh;aspect-ratio:auto;border-radius:0;background:#000}
.frame-box:-webkit-full-screen{width:100vw;height:100vh;aspect-ratio:auto;border-radius:0;background:#000}
"
DARK <- bs_theme(version = 5, bootswatch = "darkly")

# LOCAL FIX: face capture box (browser camera preview) for login / create account / update face
FACE_CAPTURE_S <- if (is.null(cfg$identity$capture_s)) 3 else cfg$identity$capture_s
FACE_READ_S <- if (is.null(cfg$identity$read_s)) 0 else cfg$identity$read_s   # LOCAL FIX: read the steps first
face_box <- function(id) div(class = "mt-2 mb-3",
  div(class = "face-box",
      tags$video(id = id, muted = NA, playsinline = NA, autoplay = NA),
      div(class = "face-msg", "Camera off")),
  tags$button(type = "button", class = "btn btn-secondary btn-sm face-on mt-2",
              `data-video` = id, "Turn on camera"),
  p(class = "text-muted small mt-1 mb-0",
    "How it works: 1) Sit about an arm's length from the camera, one person only, face centred, good light. 2) Press the button: you get a few seconds to read two head movements. 3) Then it records for about 12 seconds. Do the movements slowly, look at the camera between them, and blink normally."))

# --------------------------------------------------------------------- UI ----
monitor_ui <- page_sidebar(
  title = "Driver Monitoring System",
  theme = DARK,
  fillable = FALSE,
  sidebar = sidebar(
    width = 270,
    uiOutput("driver_card"),
    radioButtons("src", "Input", c("Laptop camera" = "cam", "Recorded video" = "vid")),
    conditionalPanel("input.src == 'cam'",
      numericInput("cam_index", "Camera index (0 = default)", value = CAM_DEFAULT, min = 0, step = 1)),
    conditionalPanel("input.src == 'vid'",
      fileInput("video", NULL, accept = c("video/mp4", ".mp4", ".avi", ".mov", ".mkv"),
                buttonLabel = "Choose video", placeholder = "no file")),
    div(class = "d-grid gap-2",
      actionButton("start", "Start monitoring", class = "btn-success"),
      actionButton("stop",  "Stop",             class = "btn-danger")),
    checkboxInput("sound", "Alarm sound", value = BEEP_DEFAULT),
    actionButton("test_sound", "Test alarm", class = "btn-secondary btn-sm"),
    hr(),
    tags$small(textOutput("loc_status")),
    tags$details(
      tags$summary(class = "small", "Set location manually"),
      numericInput("man_lat", "Latitude",  value = NA, step = 0.0001),
      numericInput("man_lon", "Longitude", value = NA, step = 0.0001),
      actionButton("set_loc", "Use this location", class = "btn-secondary btn-sm")),
    hr(),
    actionButton("enroll_face", "Update Face ID", class = "btn-info btn-sm"),
    actionButton("open_dashboard", "Open analytics dashboard", class = "btn-info btn-sm"),
    actionButton("logout", "Log out", class = "btn-secondary btn-sm"),
    hr(),
    uiOutput("session_info"),
    helpText("Educational prototype - not a vehicle safety system.")
  ),
  uiOutput("banner"),
  layout_columns(
    fill = FALSE,
    value_box("Camera",                textOutput("v_cam"),    theme = "primary"),
    value_box("Detected state",        uiOutput("v_state"),    theme = "secondary"),
    value_box("Warnings this session", textOutput("v_alerts"), theme = "warning")
  ),
  layout_columns(
    fill = FALSE, col_widths = c(6, 6),
    card(card_header("Camera"),
         div(class = "frame-box", id = "live_box",
             tags$img(id = "live_img", alt = "live camera frame"),
             # LOCAL FIX: status bar as sharp page text (was drawn into the small picture)
             div(id = "live_bar", class = "live-bar",
                 div(class = "st"), div(class = "dt"), div(class = "ft")),
             div(class = "frame-msg", textOutput("frame_msg", inline = TRUE)),
             # LOCAL FIX: full-screen button (also: double-click the video; Esc to leave)
             tags$button(id = "fs_btn", type = "button", class = "fs-btn",
                         title = "Full screen (double-click the video, Esc to leave)",
                         "⛶ Full screen"))),
    card(card_header("Eye openness (last 60 s) - red = warning"),
         plotOutput("ear_plot", height = "260px"))
  ),
  layout_columns(
    fill = FALSE,
    card(card_header("Recent events"), DTOutput("events_tbl")),
    card(card_header("My saved sessions"), DTOutput("sessions_tbl"))
  )
)

dashboard_ui <- page_sidebar(
  title = "Driver analytics dashboard",
  theme = DARK,
  fillable = FALSE,
  sidebar = sidebar(
    width = 270,
    uiOutput("driver_card"),
    div(class = "d-grid gap-2",
      actionButton("dashboard_back", "Back to monitoring", class = "btn-info"),
      actionButton("refresh_dashboard", "Refresh data", class = "btn-secondary"),
      actionButton("logout", "Log out", class = "btn-secondary btn-sm")),
    hr(),
    helpText("All numbers come from the database and only include your own sessions.")
  ),
  navset_card_tab(
    id = "dash_tabs",
    nav_panel("My sessions",
      card(card_header("Choose a session to view"),
        div(style = "max-width:260px",
            selectInput("dash_order", "Order sessions by",
                        c("Newest first" = "new", "Oldest first" = "old",
                          "Most warnings" = "warn", "Longest" = "long"))),
        helpText("Click a row to open that session. Only the session you choose is analysed."),
        DTOutput("ov_sessions_tbl"))
    ),
    nav_panel("Session viewer",
      card(
        div(class = "d-flex flex-wrap gap-2 align-items-end",
          actionButton("dash_prev", "Previous", class = "btn-secondary mb-3"),
          div(style = "min-width:300px;flex:1", uiOutput("session_picker")),
          actionButton("dash_next", "Next", class = "btn-secondary mb-3")),
        uiOutput("sv_heading")),
      layout_columns(
        fill = FALSE,
        value_box("Duration", textOutput("sv_duration"), theme = "primary"),
        value_box("Warning seconds", textOutput("sv_warn"), theme = "warning"),
        value_box("Drowsy seconds", textOutput("sv_drowsy"), theme = "secondary"),
        value_box("Look-away seconds", textOutput("sv_look"), theme = "secondary"),
        value_box("Phone seconds", textOutput("sv_phone"), theme = "secondary"),
        value_box("Possible drinking seconds", textOutput("sv_drink"), theme = "secondary"),
        value_box("Possible eating seconds", textOutput("sv_eat"), theme = "secondary")
      ),
      layout_columns(
        fill = FALSE, col_widths = c(6, 6),
        card(card_header("Eye openness (EAR) - red = warning"), plotOutput("sv_ear", height = "260px")),
        card(card_header("Behavior in this session"), plotOutput("sv_share", height = "260px"))
      ),
      layout_columns(
        fill = FALSE, col_widths = c(5, 7),
        card(card_header("Where this session was recorded"),
             plotOutput("sv_route", height = "260px"), uiOutput("sv_map_link")),
        card(card_header("Recorded events (newest first)"), DTOutput("sv_events_tbl"))
      )
    ),
    nav_panel("Statistics (selected session)",
      uiOutput("st_heading"),
      layout_columns(
        fill = FALSE, col_widths = c(6, 6),
        card(card_header("Frequency and percentage of each behavior"), DTOutput("st_freq")),
        card(card_header("Episodes and duration"), DTOutput("st_episodes"))
      ),
      layout_columns(
        fill = FALSE, col_widths = c(6, 6),
        card(card_header("Risky seconds by hour of day"), plotOutput("st_hour", height = "280px")),
        card(card_header("Confidence score distribution"), plotOutput("st_conf", height = "280px"))
      )
    ),
    nav_panel("Compare sessions",
      helpText("Optional: compares all of your sessions side by side."),
      layout_columns(
        fill = FALSE, col_widths = c(6, 6),
        card(card_header("Risky seconds per session"), plotOutput("ov_compare", height = "280px")),
        card(card_header("Share of time with a warning"), plotOutput("st_compare", height = "280px"))
      )
    ),
    nav_panel("Evaluation",
      layout_columns(
        fill = FALSE, col_widths = c(5, 7),
        card(card_header("Labeled test data"),
          p("1. Select the session in the Session viewer. 2. Download the label template, correct the",
            tags$code("label"), "column to what really happened (Normal, Drowsy, Distracted, Phone, Drinking, Eating).",
            "3. Upload it here."),
          downloadButton("labels_template", "Download label template", class = "btn-secondary btn-sm"),
          fileInput("labels_file", "Upload labeled CSV (second,label)", accept = ".csv")),
        card(card_header("Result"), uiOutput("eval_summary"),
             DTOutput("eval_cls"))
      ),
      card(card_header("Confusion matrix (rows = true label, columns = detected)"), DTOutput("eval_cm"))
    )
  )
)

ui <- page_fillable(
  theme = DARK,
  tags$head(tags$script(HTML(JS)), tags$style(HTML(CSS))),
  uiOutput("screen")
)

# ----------------------------------------------------------------- server ----
server <- function(input, output, session) {
  account      <- reactiveVal(NULL)
  access_token <- reactiveVal(NULL)
  page_view    <- reactiveVal("monitor")
  dash_refresh <- reactiveVal(0L)
  geo_v        <- reactiveVal(NULL)
  geo_msg      <- reactiveVal("Location: waiting for the browser...")
  sel_sid      <- reactiveVal(NULL)

  sign_in <- function(res) {
    access_token(res$data$access_token)
    account(res$data$user)
    page_view("monitor")
  }
  no_api <- function()
    showNotification("Cannot reach the FastAPI service. Check data/logs/backend.out and try again.",
                     type = "error", duration = NULL)

  # ---------------------------------------------------------- login screen ----
  output$screen <- renderUI({
    if (!is.null(account())) {
      if (identical(page_view(), "dashboard")) return(dashboard_ui)
      return(monitor_ui)
    }
    page_fillable(
      theme = DARK,
      div(class = "container", style = "max-width:520px;margin:6vh auto",
        card(class = "p-4",
          card_header("Safe Driving System"),
          navset_tab(id = "auth_tabs",
            nav_panel("Log in",
              div(class = "pt-3",
                textInput("login_id", "Email"),
                passwordInput("login_pw", "Password"),
                face_box("face_v_login"),     # LOCAL FIX: login = email + password + face
                actionButton("login", "Log in", class = "btn-primary"),
                p(class = "text-muted small mt-3",
                  "Login checks your password and your face. An account made before faces were ",
                  "required saves your face at this login."))),
            nav_panel("Create account",
              div(class = "pt-3",
                textInput("reg_name", "Full name"),
                textInput("reg_email", "Email"),
                passwordInput("reg_pw", "Password (at least 8 characters)"),
                passwordInput("reg_pw2", "Confirm password"),
                face_box("face_v_reg"),       # LOCAL FIX: a face is required for every account
                actionButton("signup", "Create account", class = "btn-success"),
                p(class = "text-muted small mt-3",
                  "Every account gets a permanent driver ID linked to your face. ",
                  "One face can have only one account."))),
            # LOCAL FIX: forgotten password, verified by the face saved on the account
            nav_panel("Forgot password",
              div(class = "pt-3",
                # LOCAL FIX: step 1 = verify the email with a mailed code, step 2 = new password + face
                p(class = "fw-bold mb-1", "Step 1: verify your email"),
                textInput("reset_email", "Account email"),
                actionButton("reset_send", "Send verification code", class = "btn-secondary btn-sm"),
                div(class = "mt-3",
                  textInput("reset_code", "6-digit code from the email (check spam too)"),
                  actionButton("reset_verify", "Verify code", class = "btn-secondary btn-sm")),
                hr(),
                uiOutput("reset_step2"),
                p(class = "text-muted small mt-3",
                  "Then your face is the second proof: it must match the face saved on this account. ",
                  "An account without a saved face cannot be reset here; whoever runs the app can use ",
                  tags$code("scripts/reset_password.py"), ".")))),
          p(class = "text-muted small mt-3 mb-0",
            "Accounts and all monitoring records are stored in data/dms.sqlite3.")))
    )
  })

  observeEvent(input$signup, {
    nm <- trimws(if (is.null(input$reg_name)) "" else input$reg_name)
    em <- trimws(if (is.null(input$reg_email)) "" else input$reg_email)
    pw <- if (is.null(input$reg_pw)) "" else input$reg_pw
    if (!grepl("^[^@[:space:]]+@[^@[:space:]]+[.][^@[:space:]]+$", em))
      return(showNotification("Enter a valid email address.", type = "warning"))
    if (nchar(pw) < 8)
      return(showNotification("The password needs at least 8 characters.", type = "warning"))
    if (!identical(pw, input$reg_pw2))
      return(showNotification("The two password entries do not match.", type = "warning"))
    start_capture("register", "face_v_reg", em)   # LOCAL FIX: the account is created once the face arrives
  })
  observeEvent(input$login, {
    id <- trimws(if (is.null(input$login_id)) "" else input$login_id)
    pw <- if (is.null(input$login_pw)) "" else input$login_pw
    if (!nzchar(id) || !nzchar(pw))
      return(showNotification("Enter your email and password.", type = "warning"))
    start_capture("login", "face_v_login", id)
  })
  # LOCAL FIX: email verification for "Forgot password"
  reset_ticket <- reactiveVal(NULL)
  observeEvent(input$reset_email, reset_ticket(NULL), ignoreInit = TRUE)   # another email: verify again
  output$reset_step2 <- renderUI({
    if (is.null(reset_ticket()))
      return(p(class = "text-muted", "Step 2 (new password and face) opens after your email is verified."))
    tagList(
      p(class = "fw-bold mb-1", "Step 2: new password and face"),
      passwordInput("reset_pw", "New password (at least 8 characters)"),
      passwordInput("reset_pw2", "Confirm new password"),
      face_box("face_v_reset"),
      actionButton("reset_go", "Reset password", class = "btn-warning"))
  })
  observeEvent(input$reset_send, {
    em <- trimws(if (is.null(input$reset_email)) "" else input$reset_email)
    if (!nzchar(em)) return(showNotification("Enter the account email.", type = "warning"))
    res <- tryCatch(api_request("/api/auth/reset-code", "POST", list(email = em), timeout = 30),
                    error = function(e) NULL)
    if (is.null(res)) return(no_api())
    if (res$status != 200)
      return(showNotification(paste("Code not sent:", api_error_message(res)), type = "error", duration = NULL))
    if (isTRUE(res$data$debug))
      return(showNotification(paste("DEBUG MODE is on in config/email.toml: NO email was sent.",
                                    "The code is in data/logs/backend.out. Set debug = false to email it."),
                              type = "warning", duration = NULL))
    showNotification(paste("If this email has an account, a 6-digit code was sent. It is valid for 10 minutes;",
                           "check the spam folder too. You can ask for a new one after 1 minute."),
                     type = "message", duration = 12)
  })
  observeEvent(input$reset_verify, {
    em <- trimws(if (is.null(input$reset_email)) "" else input$reset_email)
    code <- gsub("[[:space:]]", "", if (is.null(input$reset_code)) "" else input$reset_code)
    if (!nzchar(em) || nchar(code) < 4)
      return(showNotification("Enter the email and the code from the email.", type = "warning"))
    res <- tryCatch(api_request("/api/auth/reset-verify", "POST", list(email = em, code = code), timeout = 15),
                    error = function(e) NULL)
    if (is.null(res)) return(no_api())
    if (res$status != 200) {
      reset_ticket(NULL)
      return(showNotification(paste("Not verified:", api_error_message(res)), type = "error", duration = 10))
    }
    reset_ticket(res$data$ticket)
    updateTextInput(session, "reset_code", value = "")
    showNotification("Email verified. Now choose a new password and confirm with your face.",
                     type = "message", duration = 8)
  })
  observeEvent(input$reset_go, {               # LOCAL FIX: forgot password
    if (is.null(reset_ticket()))
      return(showNotification("Verify your email first.", type = "warning"))
    em <- trimws(if (is.null(input$reset_email)) "" else input$reset_email)
    pw <- if (is.null(input$reset_pw)) "" else input$reset_pw
    if (!nzchar(em)) return(showNotification("Enter the account email.", type = "warning"))
    if (nchar(pw) < 8)
      return(showNotification("The new password needs at least 8 characters.", type = "warning"))
    if (!identical(pw, input$reset_pw2))
      return(showNotification("The two password entries do not match.", type = "warning"))
    start_capture("reset", "face_v_reset", em)
  })

  # LOCAL FIX: face snapshots come from the browser (see JS 'face_capture'), then go to the API
  face_pending <- reactiveVal(NULL)
  face_challenge <- reactiveVal(NULL)   # LOCAL FIX: random head movement from the backend
  start_capture <- function(purpose, video, email) {
    # LOCAL FIX: the face check belongs to this email and costs one try for it (see backend)
    ch <- tryCatch(api_request("/api/auth/challenge", "POST", list(email = email)), error = function(e) NULL)
    if (is.null(ch)) return(no_api())
    if (ch$status != 200)
      return(showNotification(api_error_message(ch), type = "error", duration = NULL))
    face_pending(purpose)
    face_challenge(ch$data$challenge_id)
    session$sendCustomMessage("face_capture", list(purpose = purpose, video = video, seconds = FACE_CAPTURE_S,
                                                   read_s = FACE_READ_S,
                                                   steps = as.list(ch$data$texts)))
  }
  observeEvent(input$face_cap_error, {
    face_pending(NULL)
    showNotification(input$face_cap_error, type = "error", duration = NULL)
  })
  observeEvent(input$face_cap, {
    cap <- input$face_cap
    if (!identical(cap$purpose, face_pending())) return()   # an old capture: ignore
    face_pending(NULL)
    frames <- as.character(unlist(cap$frames))
    cid <- face_challenge()
    on.exit(session$sendCustomMessage("face_msg", list(text = "Camera off")))
    if (identical(cap$purpose, "register")) {
      body <- list(email = trimws(input$reg_email), name = trimws(input$reg_name),
                   password = input$reg_pw, frames = frames, challenge_id = cid)
      res <- tryCatch(api_request("/api/auth/register", "POST", body, timeout = 120), error = function(e) NULL)
      if (is.null(res)) return(no_api())
      if (res$status != 201)
        return(showNotification(paste("Account could not be created:", api_error_message(res)),
                                type = "error", duration = NULL))
      sign_in(res)
      showNotification("Account created. Your face is linked to your driver ID.", type = "message")
    } else if (identical(cap$purpose, "login")) {
      body <- list(identifier = trimws(input$login_id), password = input$login_pw, frames = frames,
                   challenge_id = cid)
      res <- tryCatch(api_request("/api/auth/login", "POST", body, timeout = 120), error = function(e) NULL)
      if (is.null(res)) return(no_api())
      if (res$status != 200)
        return(showNotification(paste("Login failed:", api_error_message(res)), type = "error", duration = NULL))
      sign_in(res)
      showNotification(paste("Signed in as", res$data$user$name), type = "message")
      if (isTRUE(res$data$face_added))
        showNotification("Your face is now saved to this account; it is checked at every login.",
                         type = "message", duration = 8)
    } else if (identical(cap$purpose, "reset")) {
      em <- trimws(input$reset_email)
      body <- list(email = em, new_password = input$reset_pw, frames = frames, challenge_id = cid,
                   ticket = reset_ticket())
      res <- tryCatch(api_request("/api/auth/reset-password", "POST", body, timeout = 120),
                      error = function(e) NULL)
      if (is.null(res)) return(no_api())
      if (res$status != 200)
        return(showNotification(paste("Password not changed:", api_error_message(res)),
                                type = "error", duration = NULL))
      reset_ticket(NULL)
      updateTextInput(session, "login_id", value = em)
      nav_select("auth_tabs", "Log in")
      showNotification("Password changed. Log in with the new password and your face.",
                       type = "message", duration = 8)
    } else if (identical(cap$purpose, "update")) {
      res <- tryCatch(api_request("/api/auth/face-enroll", "POST", list(frames = frames, challenge_id = cid),
                                  token = access_token(), timeout = 120), error = function(e) NULL)
      if (is.null(res)) return(no_api())
      if (res$status != 200)
        return(showNotification(paste("Face update failed:", api_error_message(res)),
                                type = "error", duration = NULL))
      removeModal()
      refresh_account()
      showNotification("Face ID updated.", type = "message")
    }
  })

  refresh_account <- function() {
    res <- tryCatch(api_request("/api/auth/me", token = isolate(access_token())), error = function(e) NULL)
    if (!is.null(res) && res$status == 200) account(res$data)
  }

  observeEvent(input$open_dashboard, page_view("dashboard"))
  observeEvent(input$dashboard_back, page_view("monitor"))
  observeEvent(input$refresh_dashboard, {
    dash_refresh(dash_refresh() + 1L)
    showNotification("Data refreshed.", type = "message", duration = 2)
  })

  output$driver_card <- renderUI({
    a <- account()
    if (is.null(a)) return(NULL)
    div(class = "border rounded p-2 mb-2",
      tags$b(a$name), tags$br(),
      tags$small(class = "text-muted", a$email), tags$br(),
      tags$small("Driver ID: ", tags$code(a$driver_code)), tags$br(),
      tags$small("Face ID: ",
                 if (isTRUE(a$face_enrolled)) span(class = "text-success", "enrolled")
                 else span(class = "text-warning", "not enrolled")))
  })

  # --------------------------------------------------------------- location ----
  push_location <- function(g) {
    tok <- isolate(access_token())
    if (is.null(tok) || is.null(g)) return(invisible(NULL))
    body <- list(latitude = g$lat, longitude = g$lon, source = g$src)
    if (!is.null(g$acc) && is.finite(g$acc)) body$accuracy <- g$acc
    tryCatch(api_request("/api/location", "POST", body, token = tok, timeout = 5),
             error = function(e) NULL)
    invisible(NULL)
  }
  set_geo <- function(lat, lon, acc, src) {
    v <- list(lat = lat, lon = lon, acc = acc, src = src)
    geo_v(v)
    push_location(v)
    geo_msg(if (is.finite(acc))
      sprintf("Location: %.5f, %.5f (about %.0f m, %s)", lat, lon, acc, src)
      else sprintf("Location: %.5f, %.5f (%s)", lat, lon, src))
  }
  observeEvent(account(), {
    if (!is.null(account())) session$sendCustomMessage("geo_start", list(go = TRUE))
  }, ignoreNULL = TRUE)
  observeEvent(input$geo, {
    g <- input$geo
    acc <- num(g$acc); if (!length(acc)) acc <- NA_real_
    set_geo(num(g$lat), num(g$lon), acc, "browser GPS")
  })
  observeEvent(input$geo_error, {
    if (is.null(geo_v()))
      geo_msg(paste0("Location unavailable (", input$geo_error,
                     "). Allow location in the browser or set it manually."))
  })
  observeEvent(input$set_loc, {
    la <- num(input$man_lat); lo <- num(input$man_lon)
    if (!length(la) || !length(lo) || !is.finite(la) || !is.finite(lo) || abs(la) > 90 || abs(lo) > 180)
      return(showNotification("Enter a latitude (-90..90) and longitude (-180..180).", type = "warning"))
    set_geo(la, lo, NA_real_, "manual")
  })
  observeEvent(access_token(), {            # a new login: send the last known position
    if (!is.null(access_token())) push_location(isolate(geo_v()))
  }, ignoreNULL = TRUE)
  observe({                                  # keep the position fresh while parked
    invalidateLater(30000)
    g <- isolate(geo_v())
    if (!is.null(g)) push_location(g)
  })
  output$loc_status <- renderText(geo_msg())

  # ------------------------------------------- detection service (API) ----
  # The camera pipeline runs as its own process, managed by the FastAPI service.
  # This GUI only asks it to start/stop and reads its status, so closing or
  # refreshing the page never interrupts a monitoring session.
  rv <- reactiveValues(id = NULL, source = "-")
  st <- new.env()
  st$last_frame <- ""; st$beeped <- -1
  st$last_beep <- 0   # LOCAL FIX: time of the last beep (instant beeps from the 150 ms poller)

  running_v  <- reactiveVal(FALSE)
  busy_v     <- reactiveVal(FALSE)
  failed_v   <- reactiveVal(FALSE)
  fresh_v    <- reactiveVal(FALSE)
  has_frame  <- reactiveVal(FALSE)
  log_tail   <- reactiveVal("")
  behavior_v <- reactiveVal("-")
  alert_v    <- reactiveVal(FALSE)
  elapsed_v  <- reactiveVal(NA_real_)

  reset_monitor_view <- function() {
    rv$id <- NULL; rv$source <- "-"
    st$last_frame <- ""; st$beeped <- -1
    running_v(FALSE); busy_v(FALSE); failed_v(FALSE); fresh_v(FALSE); has_frame(FALSE)
    log_tail(""); behavior_v("-"); alert_v(FALSE); elapsed_v(NA_real_)
    session$sendCustomMessage("frame", list(src = ""))
  }

  observeEvent(input$start, {
    req(account())
    if (running_v()) return(showNotification("Already running.", type = "message"))
    if (input$src == "vid") {
      if (is.null(input$video))
        return(showNotification("Choose a video file first.", type = "warning"))
      src <- normalizePath(input$video$datapath, winslash = "/")
      src_name <- input$video$name
    } else {
      idx <- suppressWarnings(as.integer(input$cam_index))
      if (is.na(idx) || idx < 0) idx <- 0L
      src <- as.character(idx)
      src_name <- paste("Laptop camera", idx)
    }
    push_location(isolate(geo_v()))
    res <- tryCatch(api_request("/api/monitor/start", "POST", list(source = src),
                                token = access_token(), timeout = 20), error = function(e) NULL)
    if (is.null(res)) return(no_api())
    if (res$status != 200)
      return(showNotification(paste("Could not start monitoring:", api_error_message(res)),
                              type = "error", duration = NULL))
    st$last_frame <- ""; st$beeped <- -1
    rv$id <- res$data$session_id; rv$source <- src_name
    has_frame(FALSE); failed_v(FALSE); fresh_v(FALSE); log_tail("")
    behavior_v("-"); alert_v(FALSE); elapsed_v(NA_real_); running_v(TRUE)
    session$sendCustomMessage("frame", list(src = ""))
  })

  observeEvent(input$stop, {
    if (!running_v()) return()
    res <- tryCatch(api_request("/api/monitor/stop", "POST", list(), token = access_token(), timeout = 10),
                    error = function(e) NULL)
    if (is.null(res)) no_api()
    else if (res$status != 200)
      showNotification(paste("Could not stop:", api_error_message(res)), type = "error")
  })
  observeEvent(input$test_sound, session$sendCustomMessage("beep", list(go = TRUE)))
  observeEvent(input$enroll_face, {
    req(account())
    if (running_v()) return(showNotification("Stop monitoring before updating Face ID (it uses the camera).",
                                             type = "warning"))
    # LOCAL FIX: same browser capture as login, in a small window
    showModal(modalDialog(title = "Update Face ID", face_box("face_v_upd"), easyClose = TRUE,
      footer = tagList(modalButton("Cancel"),
                       actionButton("update_face_go", "Capture my face", class = "btn-primary"))))
  })
  observeEvent(input$update_face_go, start_capture("update", "face_v_upd", account()$email))
  observeEvent(input$logout, {
    tok <- access_token()
    if (!is.null(tok))   # logging out on purpose also ends this driver's running session
      try(api_request("/api/auth/logout?stop_monitoring=true", "POST", list(), token = tok), silent = TRUE)
    account(NULL); access_token(NULL); sel_sid(NULL)
    page_view("monitor")
    reset_monitor_view()
  })
  session$onSessionEnded(function() {   # closing the tab only revokes the sign-in; monitoring continues
    tok <- isolate(access_token())
    if (!is.null(tok)) try(api_request("/api/auth/logout", "POST", list(), token = tok), silent = TRUE)
  })

  # one poller: service state, newest frame, freshness
  observe({
    invalidateLater(150)   # was 500: at most 2 new pictures/s on screen
    tok <- access_token()
    if (is.null(tok)) return()
    x <- tryCatch(api_request("/api/monitor/status", token = tok, timeout = 3), error = function(e) NULL)
    if (is.null(x) || x$status != 200) return()
    d <- x$data
    running_v(isTRUE(d$mine))
    busy_v(isTRUE(d$busy_other))
    if (!is.null(d$session_id) && !identical(d$session_id, isolate(rv$id))) {   # resume after a page refresh
      rv$id <- d$session_id
      rv$source <- if (is.null(d$source)) "-" else d$source
      st$last_frame <- ""; st$beeped <- -1
    }
    err <- d$error
    failed_v(!is.null(err) && nzchar(err))
    log_tail(if (is.null(err)) "" else err)
    elapsed_v(if (is.null(d$elapsed_s)) NA_real_ else num(d$elapsed_s))
    fresh <- FALSE
    if (!is.null(d$frame)) {
      has_frame(TRUE)
      fresh <- isTRUE(d$mine) && isTRUE(num(d$frame_age_s) < 5)
      if (!identical(d$frame, st$last_frame)) {
        st$last_frame <- d$frame
        session$sendCustomMessage("frame", list(src = paste0("live/", d$frame), bar = d$overlay))
      }
    }
    fresh_v(fresh)
    # LOCAL FIX: beep as soon as the camera process reports an alert (was: once per saved
    # second, 1-3 s late). The double beep lasts ~0.55 s, so repeat at most every 0.6 s.
    if (isTRUE(d$alert_now) && isTRUE(isolate(input$sound))) {
      now <- as.numeric(Sys.time())
      if (now - st$last_beep >= 0.6) {
        st$last_beep <- now
        session$sendCustomMessage("beep", list(go = TRUE))
      }
    } else if (st$last_beep > 0) {
      # LOCAL FIX: alarm over -> cut the beep that is still playing (it ran on for up to 0.55 s)
      st$last_beep <- 0
      session$sendCustomMessage("beep_stop", list(go = TRUE))
    }
  })

  # ------------------------------------------------ live events (database) ----
  events <- reactivePoll(
    1000, session,
    checkFunc = function() {
      id <- rv$id; tok <- access_token()
      if (is.null(id) || is.null(tok)) return("none")
      x <- tryCatch(api_request(paste0("/api/dashboard/events?limit=1&session_id=",
                                       URLencode(id, reserved = TRUE)), token = tok, timeout = 3),
                    error = function(e) NULL)
      if (is.null(x) || x$status != 200 || !is.data.frame(x$data$events)) "empty"
      else paste(x$data$events$id, collapse = "")
    },
    valueFunc = function() {
      id <- rv$id; tok <- access_token()
      if (is.null(id) || is.null(tok)) return(NULL)
      api_df(paste0("/api/dashboard/events?limit=600&order=asc&session_id=",
                    URLencode(id, reserved = TRUE)), "events", tok)
    }
  )

  observe({
    d <- events()
    if (is.null(d)) { behavior_v("-"); alert_v(FALSE); return() }
    l <- d[nrow(d), ]
    a <- isTRUE(num(l$alert) == 1)
    behavior_v(as.character(l$behavior))
    alert_v(a)
    # LOCAL FIX: the beep now comes from the live poller above (alert_now), not from here,
    # so it is not 1-3 s late and does not double up.
  })

  output$v_cam <- renderText({
    if (is.null(rv$id)) "Off"
    else if (failed_v()) "Error"
    else if (running_v()) { if (fresh_v()) "Live" else "Starting..." }
    else "Finished"
  })
  output$v_state <- renderUI({
    if (is.null(rv$id)) return("-")
    if (alert_v()) tags$b("WARNING: ", behavior_v()) else behavior_v()
  })
  output$v_alerts <- renderText({
    d <- events()
    if (is.null(d)) "0" else as.character(sum(num(d$alert) == 1, na.rm = TRUE))
  })
  output$banner <- renderUI({
    if (busy_v())
      return(div(class = "alert alert-warning",
                 "The camera is being used by another driver's monitoring session."))
    if (failed_v())
      return(div(class = "alert alert-danger",
                 tags$b("Monitoring failed. Last lines of the Python log:"),
                 tags$pre(class = "log-tail", log_tail())))
    if (!running_v() || !fresh_v()) return(NULL)
    b <- behavior_v()
    if (alert_v())
      div(class = "alert alert-danger fs-4 text-center",
          paste0("\u26A0 ", behavior_v(), " - check the driver."))
    else if (b == "Calibrating")
      div(class = "alert alert-info text-center", "Calibrating... look straight at the camera.")
    else if (b == "No face detected")
      div(class = "alert alert-warning text-center", "No face detected. Center your face in the camera.")
  })
  output$frame_msg <- renderText({
    if (has_frame()) ""
    else if (is.null(rv$id)) "Choose an input and press 'Start monitoring'."
    else if (failed_v()) "Camera / analysis failed - see the red message above."
    else if (running_v()) "Waiting for camera frames..."
    else "No preview frame was produced."
  })
  output$ear_plot <- renderPlot({
    d <- events()
    if (is.null(d)) return(msg_plot("Start monitoring to see analysis."))
    d <- tail(d, 60)
    d$ear_mean <- num(d$ear_mean); d$second <- num(d$second); d$alert <- num(d$alert)
    d <- d[is.finite(d$ear_mean) & is.finite(d$second), ]
    if (!nrow(d)) return(msg_plot("No face samples yet."))
    plot_par(mar = c(3.5, 4, 1, 1))
    plot(d$second, d$ear_mean, type = "b", pch = 16, cex = 0.6, lwd = 2, col = "#3498db",
         xlab = "Second", ylab = "EAR (mean)", ylim = c(0, max(0.4, d$ear_mean)))
    a <- d[!is.na(d$alert) & d$alert == 1, ]
    if (nrow(a)) points(a$second, a$ear_mean, pch = 19, col = "red", cex = 1.5)
  }, bg = "transparent")

  empty_ev <- data.frame(timestamp = character(), behavior = character(),
                         confidence = numeric(), alert = integer())
  output$events_tbl <- renderDT(
    datatable(empty_ev, rownames = FALSE,
              options = list(dom = "t", pageLength = 15, ordering = FALSE,
                             language = list(emptyTable = "Start monitoring to see analysis.")))
  )
  ev_proxy <- dataTableProxy("events_tbl")
  observe({
    d <- events()
    tbl <- empty_ev
    if (!is.null(d) && all(names(empty_ev) %in% names(d))) {
      x <- d[, names(empty_ev), drop = FALSE]
      tbl <- head(x[rev(seq_len(nrow(x))), , drop = FALSE], 15)
    }
    replaceData(ev_proxy, tbl, resetPaging = FALSE, rownames = FALSE)
  })

  output$session_info <- renderUI({
    d <- events()
    tagList(
      p(strong("Session: "),  if (is.null(rv$id)) "-" else rv$id),
      p(strong("Duration: "), if (is.finite(elapsed_v())) fmt_dur(elapsed_v())
                              else if (is.null(d)) "0 s" else "starting..."),
      p(strong("Source: "),   rv$source),
      p(tags$small(class = "text-muted", "Detection runs as a separate service"))
    )
  })

  # ------------------------------------------------------ dashboard data ----
  dashboard_data <- reactivePoll(
    3000, session,
    checkFunc = function() {
      tok <- access_token()
      sig <- dash_refresh()
      if (is.null(tok)) return("signed-out")
      x <- tryCatch(api_request("/api/dashboard/sessions", token = tok, timeout = 5), error = function(e) NULL)
      if (is.null(x) || x$status != 200) return("backend-unavailable")
      r <- x$data$sessions
      if (is.data.frame(r) && nrow(r))
        paste(sig, paste(r$session_id, r$seconds, r$warning_seconds, r$ended_at, collapse = "|"))
      else paste(sig, "no-sessions")
    },
    valueFunc = function() {
      tok <- access_token()
      if (is.null(tok)) return(NULL)
      list(sessions = api_df("/api/dashboard/sessions", "sessions", tok))
    }
  )
  sessions_df <- reactive({
    d <- dashboard_data()
    if (is.null(d) || is.null(d$sessions)) return(NULL)
    s <- d$sessions
    for (k in c("seq", "seconds", "samples", "warning_seconds", "lookaway_seconds", "phone_seconds",
                "eating_seconds", "drinking_seconds", "drowsy_seconds", "avg_ear", "start_latitude",
                "start_longitude"))
      s[[k]] <- num(s[[k]])
    s
  })
  all_events <- reactive({
    req(account())
    dashboard_data()
    tok <- access_token()
    if (is.null(tok)) return(NULL)
    d <- api_df("/api/dashboard/events?limit=50000&order=asc", "events", tok)
    if (is.null(d)) return(NULL)
    for (k in c("second", "alert", "ear_mean", "confidence", "latitude", "longitude"))
      d[[k]] <- num(d[[k]])
    d$cls  <- classify(d$behavior)
    d$hour <- suppressWarnings(as.integer(substr(d$timestamp, 12, 13)))
    s <- sessions_df()
    d$seq <- if (is.null(s)) NA_real_ else s$seq[match(d$session_id, s$session_id)]
    d
  })

  ordered_sessions <- reactive({
    s <- sessions_df()
    if (is.null(s)) return(NULL)
    how <- if (is.null(input$dash_order)) "new" else input$dash_order
    o <- switch(how,
      old  = order(s$started_at, s$session_id),
      warn = order(-s$warning_seconds, s$started_at),
      long = order(-s$seconds, s$started_at),
      order(s$started_at, s$session_id, decreasing = TRUE))
    s[o, , drop = FALSE]
  })
  current_sid <- reactive({
    o <- ordered_sessions()
    if (is.null(o)) return(NULL)
    s <- sel_sid()
    if (!is.null(s) && s %in% o$session_id) s else o$session_id[1]
  })
  selected_session <- reactive({
    o <- ordered_sessions(); sid <- current_sid()
    if (is.null(o) || is.null(sid)) NULL else o[match(sid, o$session_id), , drop = FALSE]
  })
  session_events <- reactive({
    ev <- all_events(); sid <- current_sid()
    if (is.null(ev) || is.null(sid)) return(NULL)
    d <- ev[ev$session_id == sid, , drop = FALSE]
    if (nrow(d)) d else NULL
  })

  # the dropdown is only rebuilt when the list of sessions really changes
  picker_choices <- reactiveVal(NULL)
  observe({
    o <- ordered_sessions()
    ch <- if (is.null(o)) character() else
      stats::setNames(o$session_id, sprintf("#%d  |  %s", o$seq, o$started_at))
    if (!identical(ch, isolate(picker_choices()))) picker_choices(ch)
  })
  output$session_picker <- renderUI({
    ch <- picker_choices()
    page_view()
    if (!length(ch)) return(helpText("No recorded sessions yet. Run a monitoring session first."))
    selectInput("dash_session", "Session", choices = ch,
                selected = isolate(current_sid()), width = "100%")
  })
  observeEvent(input$dash_session, {
    if (!is.null(input$dash_session) && nzchar(input$dash_session)) sel_sid(input$dash_session)
  })
  move_session <- function(delta) {
    o <- ordered_sessions(); cur <- current_sid()
    if (is.null(o) || is.null(cur)) return()
    j <- match(cur, o$session_id) + delta
    if (is.na(j) || j < 1 || j > nrow(o)) return()
    sel_sid(o$session_id[j])
    updateSelectInput(session, "dash_session", selected = o$session_id[j])
  }
  observeEvent(input$dash_prev, move_session(-1))
  observeEvent(input$dash_next, move_session(1))

  # ------------------------------------------------------------- overview ----
  output$ov_sessions <- renderText({ s <- sessions_df(); if (is.null(s)) "0" else as.character(nrow(s)) })
  output$ov_minutes  <- renderText({
    s <- sessions_df(); if (is.null(s)) "0 s" else fmt_dur(sum(s$seconds))
  })
  output$ov_warn <- renderText({ s <- sessions_df(); if (is.null(s)) "0" else as.character(sum(s$warning_seconds)) })
  output$ov_rate <- renderText({
    s <- sessions_df()
    if (is.null(s) || sum(s$samples) == 0) "-" else sprintf("%.1f%%", 100 * sum(s$warning_seconds) / sum(s$samples))
  })
  output$ov_share <- renderPlot(share_plot(all_events()), bg = "transparent")
  output$ov_compare <- renderPlot({
    s <- sessions_df()
    if (is.null(s)) return(msg_plot("No recorded sessions yet."))
    s <- s[order(s$seq), , drop = FALSE]
    m <- rbind(Drowsy = s$drowsy_seconds, Distracted = s$lookaway_seconds,
               Phone = s$phone_seconds, Drinking = s$drinking_seconds, Eating = s$eating_seconds)
    plot_par(mar = c(4, 4, 1, 1))
    barplot(m, names.arg = paste0("#", s$seq), col = CLASS_COL[rownames(m)], border = NA,
            xlab = "Session", ylab = "Seconds", legend.text = TRUE,
            args.legend = list(x = "topright", bty = "n", text.col = "grey80"))
  }, bg = "transparent")
  output$ov_sessions_tbl <- renderDT({
    o <- ordered_sessions()
    if (is.null(o)) return(datatable(data.frame(note = "No recorded sessions yet"), rownames = FALSE))
    x <- data.frame(
      `Session #` = o$seq, Started = o$started_at, Duration = vapply(o$seconds, fmt_dur, ""),
      Warnings = o$warning_seconds, Drowsy = o$drowsy_seconds, `Look away` = o$lookaway_seconds,
      Phone = o$phone_seconds, Drinking = o$drinking_seconds, Eating = o$eating_seconds,
      `Avg EAR` = round(o$avg_ear, 3),
      Latitude = round(o$start_latitude, 5), Longitude = round(o$start_longitude, 5),
      check.names = FALSE)
    datatable(x, rownames = FALSE, selection = "single",
              options = list(pageLength = 10, scrollX = TRUE, ordering = FALSE))
  })
  observeEvent(input$ov_sessions_tbl_rows_selected, {
    i <- input$ov_sessions_tbl_rows_selected
    o <- ordered_sessions()
    if (is.null(o) || !length(i) || i > nrow(o)) return()
    sel_sid(o$session_id[i])
    updateSelectInput(session, "dash_session", selected = o$session_id[i])
    nav_select("dash_tabs", "Session viewer")
  })

  # ------------------------------------------------------- session viewer ----
  sv_metric <- function(col) {
    x <- selected_session()
    if (is.null(x)) "-" else as.character(x[[col]][1])
  }
  output$sv_duration <- renderText({
    x <- selected_session()
    if (is.null(x)) "-" else fmt_dur(x$seconds[1])
  })
  output$sv_warn   <- renderText(sv_metric("warning_seconds"))
  output$sv_drowsy <- renderText(sv_metric("drowsy_seconds"))
  output$sv_look   <- renderText(sv_metric("lookaway_seconds"))
  output$sv_phone  <- renderText(sv_metric("phone_seconds"))
  output$sv_drink  <- renderText(sv_metric("drinking_seconds"))
  output$sv_eat    <- renderText(sv_metric("eating_seconds"))
  output$sv_heading <- renderUI({
    x <- selected_session(); o <- ordered_sessions()
    if (is.null(x))
      return(div(class = "alert alert-secondary mb-0",
                 "No saved session is available yet. Finish a monitoring session, then refresh."))
    pos <- match(x$session_id[1], o$session_id)
    div(class = "alert alert-info mb-0",
        tags$b(sprintf("Session #%d", x$seq[1])), sprintf("  (position %d of %d in this list)", pos, nrow(o)),
        tags$br(), tags$b("Started: "), x$started_at[1],
        if (!is.na(x$ended_at[1])) tagList(tags$b("   Ended: "), x$ended_at[1])
        else tags$b("   (still running)"),
        tags$br(), tags$b("Input: "), x$source[1], tags$b("   Session ID: "), x$session_id[1])
  })
  output$sv_ear <- renderPlot({
    d <- session_events()
    if (is.null(d)) return(msg_plot("Choose a session with recorded data."))
    d <- d[is.finite(d$ear_mean) & is.finite(d$second), ]
    if (!nrow(d)) return(msg_plot("No face samples in this session."))
    plot_par(mar = c(4, 4, 1, 1))
    plot(d$second, d$ear_mean, type = "l", lwd = 2, col = "#3498db", xlab = "Second",
         ylab = "EAR (mean)", ylim = c(0, max(0.4, d$ear_mean)))
    a <- d[!is.na(d$alert) & d$alert == 1, ]
    if (nrow(a)) points(a$second, a$ear_mean, pch = 19, col = "red", cex = 0.9)
  }, bg = "transparent")
  output$sv_share <- renderPlot(share_plot(session_events()), bg = "transparent")
  output$sv_route <- renderPlot({
    d <- session_events()
    if (is.null(d)) return(msg_plot("Choose a session with recorded data."))
    ok <- is.finite(d$latitude) & is.finite(d$longitude)
    if (!any(ok))
      return(msg_plot("No location was recorded for this session.\nAllow location in the browser\n(or set it manually) before starting."))
    la <- d$latitude[ok]; lo <- d$longitude[ok]; al <- which(d$alert[ok] == 1)
    pad <- 0.0015
    plot_par(mar = c(4, 4.5, 1, 1))
    plot(lo, la, type = "o", pch = 16, cex = 0.6, col = "#3498db", xlab = "Longitude", ylab = "Latitude",
         xlim = range(lo) + c(-pad, pad), ylim = range(la) + c(-pad, pad),
         asp = 1 / cos(mean(la) * pi / 180))
    if (length(al)) points(lo[al], la[al], pch = 19, col = "red", cex = 1.3)
    points(lo[1], la[1], pch = 17, col = "#2ecc71", cex = 1.8)
    points(lo[length(lo)], la[length(la)], pch = 15, col = "#f1c40f", cex = 1.4)
    legend("topright", c("start", "end", "warning"), pch = c(17, 15, 19),
           col = c("#2ecc71", "#f1c40f", "red"), bty = "n", text.col = "grey80")
  }, bg = "transparent")
  output$sv_map_link <- renderUI({
    x <- selected_session()
    if (is.null(x) || !is.finite(x$start_latitude[1])) return(NULL)
    la <- x$start_latitude[1]; lo <- x$start_longitude[1]
    tags$a(href = sprintf("https://www.openstreetmap.org/?mlat=%f&mlon=%f#map=16/%f/%f", la, lo, la, lo),
           target = "_blank", sprintf("Open start point (%.5f, %.5f) on OpenStreetMap", la, lo))
  })
  output$sv_events_tbl <- renderDT({
    d <- session_events()
    if (is.null(d)) return(datatable(data.frame(note = "No event details recorded"), rownames = FALSE))
    x <- d[rev(seq_len(nrow(d))),
           c("second", "timestamp", "behavior", "confidence", "alert", "ear_mean",
             "blink_rate", "look_direction", "latitude", "longitude"), drop = FALSE]
    datatable(x, rownames = FALSE, options = list(pageLength = 10, scrollX = TRUE, ordering = FALSE))
  })

  # ----------------------------------------------------------- statistics ----
  output$st_heading <- renderUI({
    x <- selected_session()
    if (is.null(x)) div(class = "alert alert-secondary", "Open a session from the My sessions tab first.")
    else div(class = "alert alert-info", tags$b(sprintf("Session #%d", x$seq[1])), "  ", x$started_at[1])
  })
  output$st_freq <- renderDT({
    ev <- session_events()
    if (is.null(ev)) return(datatable(data.frame(note = "No recorded data yet"), rownames = FALSE))
    tb <- table(ev$cls)
    x <- data.frame(Behavior = names(tb), Seconds = as.integer(tb),
                    Percent = round(100 * as.numeric(tb) / sum(tb), 1))
    datatable(x, rownames = FALSE, options = list(dom = "t", ordering = FALSE))
  })
  output$st_episodes <- renderDT({
    x <- episode_table(session_events())
    if (is.null(x)) return(datatable(data.frame(note = "No recorded data yet"), rownames = FALSE))
    datatable(x, rownames = FALSE, options = list(pageLength = 8, ordering = FALSE))
  })
  output$st_hour <- renderPlot({
    ev <- session_events()
    if (is.null(ev)) return(msg_plot("No recorded data yet."))
    r <- ev[ev$cls %in% RISKY & is.finite(ev$hour), , drop = FALSE]
    if (!nrow(r)) return(msg_plot("No risky behavior recorded yet."))
    tb <- table(factor(r$hour, levels = 0:23))
    plot_par(mar = c(4, 4, 1, 1))
    barplot(as.numeric(tb), names.arg = 0:23, col = "#e67e22", border = NA,
            xlab = "Hour of day", ylab = "Risky seconds")
  }, bg = "transparent")
  output$st_conf <- renderPlot({
    ev <- session_events()
    if (is.null(ev)) return(msg_plot("No recorded data yet."))
    d <- ev[ev$cls != "No data" & is.finite(ev$confidence), , drop = FALSE]
    d$cls <- droplevels(d$cls)
    if (!nrow(d)) return(msg_plot("No confidence scores yet."))
    plot_par(mar = c(4, 4, 1, 1))
    boxplot(confidence ~ cls, data = d, col = CLASS_COL[levels(d$cls)], border = "grey80",
            xlab = "", ylab = "Confidence score", ylim = c(0, 1))
  }, bg = "transparent")
  output$st_compare <- renderPlot({
    s <- sessions_df()
    if (is.null(s)) return(msg_plot("No recorded sessions yet."))
    s <- s[order(s$seq), , drop = FALSE]
    rate <- ifelse(s$samples > 0, 100 * s$warning_seconds / s$samples, 0)
    plot_par(mar = c(4, 4, 1, 1))
    b <- barplot(rate, names.arg = paste0("#", s$seq), col = "#e74c3c", border = NA,
                 xlab = "Session", ylab = "% of session with a warning", ylim = c(0, max(10, max(rate) * 1.2)))
    text(b, rate, sprintf("%.1f%%", rate), pos = 3, col = "grey85", xpd = NA)
  }, bg = "transparent")

  # ----------------------------------------------------------- evaluation ----
  output$labels_template <- downloadHandler(
    filename = function() paste0("labels_", current_sid(), ".csv"),
    content = function(file) {
      ev <- session_events()
      d <- if (is.null(ev)) data.frame(second = integer(), label = character())
           else data.frame(second = ev$second, label = as.character(ev$cls))
      write.csv(d, file, row.names = FALSE)
    })
  eval_result <- reactive({
    f <- input$labels_file
    req(f)
    ev <- session_events()
    validate(need(!is.null(ev), "Select a session with recorded data first."))
    lab <- tryCatch(read.csv(f$datapath, stringsAsFactors = FALSE), error = function(e) NULL)
    if (!is.null(lab)) names(lab) <- tolower(trimws(names(lab)))
    validate(need(!is.null(lab) && all(c("second", "label") %in% names(lab)),
                  "The CSV needs the columns: second,label"))
    lab$truth  <- label_map(lab$label)
    lab$second <- num(lab$second)
    lab <- lab[!is.na(lab$truth) & is.finite(lab$second), , drop = FALSE]
    hw <- num(cfg$eval$hit_window_s); ed <- num(cfg$eval$edge_drop_s)
    m <- score_labels(num(ev$second), ev$cls, lab$second, lab$truth, hw, ed)
    validate(need(nrow(m) > 0, "No matching seconds between the CSV and the selected session."))
    lv <- CLASSES[CLASSES %in% c(m$truth, m$pred)]
    cm <- table(Truth = factor(m$truth, levels = lv), Predicted = factor(m$pred, levels = lv))
    list(cm = cm, n = nrow(m), acc = sum(diag(cm)) / sum(cm), hw = hw, ed = ed)
  })
  output$eval_summary <- renderUI({
    r <- eval_result()
    div(class = "alert alert-info",
        tags$b(sprintf("Accuracy: %.1f%%", 100 * r$acc)), sprintf("  (%d labeled seconds compared)", r$n),
        tags$br(), tags$small(sprintf(
          "A detection within ±%g s of the label counts as a hit; %g s at each act start/end is not scored.",
          r$hw, r$ed)))
  })
  output$eval_cm <- renderDT({
    cm <- eval_result()$cm
    x <- cbind(Truth = rownames(cm), as.data.frame.matrix(cm))
    datatable(x, rownames = FALSE, options = list(dom = "t", ordering = FALSE))
  })
  output$eval_cls <- renderDT({
    cm <- eval_result()$cm
    tp <- diag(cm)
    prec <- tp / colSums(cm); rec <- tp / rowSums(cm)
    prec[!is.finite(prec)] <- NA; rec[!is.finite(rec)] <- NA
    x <- data.frame(Class = rownames(cm), Precision = round(prec, 3), Recall = round(rec, 3),
                    Support = as.integer(rowSums(cm)))
    datatable(x, rownames = FALSE, options = list(dom = "t", ordering = FALSE))
  })

  # ------------------------------------------------ monitor page: sessions ----
  output$sessions_tbl <- renderDT({
    o <- sessions_df()
    if (is.null(o)) return(datatable(data.frame(note = "No sessions yet"), rownames = FALSE,
                                     options = list(dom = "t")))
    o <- o[order(o$seq, decreasing = TRUE), , drop = FALSE]
    x <- data.frame(`#` = o$seq, Started = o$started_at, Duration = vapply(o$seconds, fmt_dur, ""),
                    Warnings = o$warning_seconds, check.names = FALSE)
    datatable(x, rownames = FALSE, options = list(dom = "tp", pageLength = 8, ordering = FALSE))
  })
}

onStop(function() {
  if (isTRUE(API_OWNED) && !is.null(API_PROCESS) && API_PROCESS$is_alive()) {
    try(file.create(STOP_FILE), silent = TRUE)   # also end a running camera session
    Sys.sleep(2)
    try(API_PROCESS$kill(), silent = TRUE)
  }
})
shinyApp(ui, server)
