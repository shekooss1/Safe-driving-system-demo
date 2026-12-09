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
SESSIONS <- file.path(ROOT_DIR, cfg$log$sessions_file)
LIVE_DIR <- file.path(dirname(LOG_DIR), "live")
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

backend_ready <- function() {
  x <- tryCatch(api_request("/api/health",timeout=1),error=function(e) NULL)
  !is.null(x) && x$status==200 && identical(x$data$service,"safe-driving-system")
}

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

read_safe <- function(f) {
  if (!file.exists(f)) return(NULL)
  d <- tryCatch(suppressWarnings(read.csv(f, stringsAsFactors = FALSE)),
                error = function(e) NULL)
  if (is.null(d) || nrow(d) == 0) NULL else d
}

# Browser side: flicker-free live frame (preload, then swap) + alarm beep.
JS <- "
$(function () {
  Shiny.addCustomMessageHandler('frame', function (m) {
    var img = document.getElementById('live_img');
    if (!m.src) { img.style.display = 'none'; img.removeAttribute('src'); return; }
    var pre = new Image();
    pre.onload = function () { img.src = m.src; img.style.display = 'block'; };
    pre.src = m.src;
  });
  var ac = null;
  function audio() {
    if (!ac) { var C = window.AudioContext || window.webkitAudioContext; if (C) ac = new C(); }
    if (ac && ac.state === 'suspended') ac.resume();
    return ac;
  }
  document.addEventListener('click', audio);   // browsers need one click to allow sound
  Shiny.addCustomMessageHandler('beep', function (m) {
    var a = audio(); if (!a) return;
    var t = a.currentTime;
    [0, 0.3].forEach(function (off) {
      var o = a.createOscillator(), g = a.createGain();
      o.type = 'square'; o.frequency.value = 880;
      g.gain.setValueAtTime(0.0001, t + off);
      g.gain.exponentialRampToValueAtTime(0.25, t + off + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, t + off + 0.22);
      o.connect(g); g.connect(a.destination); o.start(t + off); o.stop(t + off + 0.25);
    });
  });
});
"
CSS <- "
.frame-box{position:relative;width:100%;aspect-ratio:16/9;background:#111;border-radius:8px;overflow:hidden}
.frame-box img{width:100%;height:100%;object-fit:contain;display:none}
.frame-msg{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
           color:#aaa;text-align:center;padding:1rem;pointer-events:none}
.log-tail{max-height:160px;overflow:auto;font-size:.8rem;text-align:left;margin:.5rem 0 0}
"

# --------------------------------------------------------------------- UI ----
monitor_ui <- page_sidebar(
  title = "Driver Monitoring System",
  theme = bs_theme(version = 5, bootswatch = "darkly"),
  fillable = FALSE,
  tags$head(tags$script(HTML(JS)), tags$style(HTML(CSS))),
  sidebar = sidebar(
    width = 260,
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
    actionButton("test_sound", "Test alarm", class = "btn-outline-light btn-sm"),
    actionButton("enroll_face", "Enroll / update Face ID", class = "btn-outline-info btn-sm"),
    actionButton("open_dashboard", "Open analysis dashboard", class = "btn-outline-info btn-sm"),
    actionButton("logout", "Log out", class = "btn-outline-light btn-sm"),
    hr(),
    uiOutput("session_info"),
    hr(),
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
         div(class = "frame-box",
             tags$img(id = "live_img", alt = "live camera frame"),
             div(class = "frame-msg", textOutput("frame_msg", inline = TRUE)))),
    card(card_header("Eye openness (last 60 s) - red = warning"),
         plotOutput("ear_plot", height = "260px"))
  ),
  layout_columns(
    card(card_header("Recent events"), DTOutput("events_tbl")),
    card(card_header("Saved sessions"), DTOutput("sessions_tbl"))
  )
)

dashboard_ui <- page_sidebar(
  title = "Analysis dashboard",
  theme = bs_theme(version = 5, bootswatch = "darkly"),
  fillable = FALSE,
  sidebar = sidebar(
    width = 280,
    actionButton("dashboard_back", "Back to monitoring", class = "btn-outline-info"),
    selectInput("dash_session", "Choose a recorded session", choices = NULL),
    actionButton("refresh_dashboard", "Refresh sessions", class = "btn-outline-light"),
    hr(),
    actionButton("logout", "Log out", class = "btn-outline-light btn-sm"),
    helpText("Choose a session to inspect only its recorded results.")
  ),
  h3("Your driving history"),
  layout_columns(
    value_box("All-time monitoring", textOutput("dash_total_minutes"), theme = "primary"),
    value_box("All-time warning seconds", textOutput("dash_total_warnings"), theme = "warning"),
    value_box("Recorded sessions", textOutput("dash_total_sessions"), theme = "secondary")
  ),
  uiOutput("dash_session_heading"),
  layout_columns(
    value_box("Session duration", textOutput("dash_duration"), theme = "primary"),
    value_box("Warning seconds", textOutput("dash_warnings"), theme = "warning"),
    value_box("Look-away seconds", textOutput("dash_lookaway"), theme = "secondary"),
    value_box("Phone seconds", textOutput("dash_phone"), theme = "secondary"),
    value_box("Possible eating seconds", textOutput("dash_eating"), theme = "secondary"),
    value_box("Drowsy seconds", textOutput("dash_drowsy"), theme = "secondary")
  ),
  layout_columns(
    card(card_header("Selected session: warning history"), plotOutput("dash_plot", height = "300px")),
    card(card_header("Selected session: recorded details"), DTOutput("dash_events_tbl"))
  ),
  card(card_header("All recorded sessions"), DTOutput("dash_sessions_tbl"))
)

ui <- page_fillable(uiOutput("screen"))

# ----------------------------------------------------------------- server ----
server <- function(input, output, session) {
  account <- reactiveVal(NULL)
  access_token <- reactiveVal(NULL)
  page_view <- reactiveVal("monitor")
  output$screen <- renderUI({
    if (!is.null(account())) {
      if (identical(page_view(), "dashboard")) return(dashboard_ui)
      return(monitor_ui)
    }
    page_fillable(
      div(class = "container", style = "max-width:520px;margin:8vh auto",
        card(class = "p-4",
          card_header("Safe Driving System - sign in"),
          textInput("account_name", "Username"),
          passwordInput("account_password", "Password"),
          passwordInput("account_password_confirm", "Confirm password (for new accounts)"),
          div(class = "d-flex gap-2",
            actionButton("login", "Log in", class = "btn-primary"),
            actionButton("signup", "Create account", class = "btn-success"),
            actionButton("face_login", "Face ID login", class = "btn-outline-info")),
          p(class = "text-muted mt-3", "If you already tried creating this account, use Log in with the same username and password. Face ID is optional."),
          p(class = "text-muted small", "The local FastAPI service stores accounts and monitoring records in data/dms.sqlite3.")))
    )
  })
  observeEvent(input$signup, {
    nm <- if (is.null(input$account_name)) "" else trimws(input$account_name)
    pw <- if (is.null(input$account_password)) "" else input$account_password
    confirm <- if (is.null(input$account_password_confirm)) "" else input$account_password_confirm
    if (nchar(nm) < 3 || nchar(nm) > 64 || nchar(pw) < 8 || nchar(pw) > 256)
      return(showNotification("Use a username with 3+ characters and a password with 8+ characters.", type="warning"))
    if (!identical(pw,confirm))
      return(showNotification("The two password entries do not match.",type="warning"))
    result <- tryCatch(api_request("/api/auth/register","POST",list(username=nm,password=pw)),
                       error=function(e) NULL)
    if (is.null(result))
      return(showNotification("Cannot reach the FastAPI service. Check data/logs/backend.out and try again.",type="error",duration=NULL))
    if (result$status != 201)
      return(showNotification(paste("Account could not be created:",api_error_message(result)),type="error",duration=NULL))
    access_token(result$data$access_token); account(result$data$user)
    page_view("monitor")
    showNotification("Account created. You are signed in.", type="message")
  })
  observeEvent(input$login, {
    nm <- if (is.null(input$account_name)) "" else trimws(input$account_name)
    pw <- if (is.null(input$account_password)) "" else input$account_password
    result <- tryCatch(api_request("/api/auth/login","POST",list(username=nm,password=pw)),
                       error=function(e) NULL)
    if (is.null(result))
      return(showNotification("Cannot reach the FastAPI service. Check data/logs/backend.out and try again.",type="error",duration=NULL))
    if (result$status != 200)
      return(showNotification(paste("Login failed:",api_error_message(result)),type="error"))
    access_token(result$data$access_token); account(result$data$user)
    page_view("monitor")
    showNotification(paste("Signed in as",result$data$user$username), type="message")
  })
  observeEvent(input$face_login, {
    result <- tryCatch(api_request("/api/auth/face-login","POST",list(),timeout=600),
                       error=function(e) NULL)
    if (is.null(result))
      return(showNotification("Cannot reach the FastAPI service. Check data/logs/backend.out.",type="error",duration=NULL))
    if (result$status != 200)
      return(showNotification(paste("Face login failed:",api_error_message(result)),type="error",duration=NULL))
    access_token(result$data$access_token); account(result$data$user)
    page_view("monitor")
    showNotification(paste("Signed in as",result$data$user$username),type="message")
  })
  observeEvent(input$open_dashboard, page_view("dashboard"))
  observeEvent(input$dashboard_back, page_view("monitor"))
  observeEvent(input$refresh_dashboard, {
    dash_refresh(dash_refresh() + 1L)
    showNotification("Session list refreshed.",type="message",duration=2)
  })

  stop_file <- file.path(LIVE_DIR, "stop")
  rv <- reactiveValues(id = NULL, proc = NULL, source = "-")
  st <- new.env()                       # plain (non-reactive) bookkeeping
  st$stop_at <- NULL; st$killed <- FALSE; st$last_frame <- ""; st$beeped <- -1

  # reactiveVal only invalidates when its value really changes -> no flicker
  running_v <- reactiveVal(FALSE)
  failed_v  <- reactiveVal(FALSE)
  fresh_v   <- reactiveVal(FALSE)
  has_frame <- reactiveVal(FALSE)
  log_tail  <- reactiveVal("")
  behavior_v <- reactiveVal("-")
  alert_v    <- reactiveVal(FALSE)

  # ---- start / stop ----
  observeEvent(input$start, {
    req(account())
    if (running_v()) return(showNotification("Already running.", type = "message"))
    if (input$src == "vid") {
      if (is.null(input$video))
        return(showNotification("Choose a video file first.", type = "warning"))
      src_args <- c("--source", normalizePath(input$video$datapath, winslash = "/"))
      src_name <- input$video$name
    } else {
      idx <- suppressWarnings(as.integer(input$cam_index))
      if (is.na(idx) || idx < 0) idx <- 0L
      src_args <- c("--source", as.character(idx))
      src_name <- paste("Laptop camera", idx)
    }
    unlink(stop_file)
    id  <- paste0(gsub("[.]", "", format(Sys.time(), "%Y%m%d_%H%M%OS3")),
                  "_u", account()$id)
    out <- file.path(LOG_DIR, paste0(id, ".out"))
    proc <- tryCatch(
      process$new(PYTHON, c("-m", "dms", "--session", id, "--user-id",
                            as.character(account()$id), src_args),
                  wd = ROOT_DIR, stdout = out, stderr = "2>&1",
                  env = c("current", PYTHONUNBUFFERED = "1",
                          OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS = "0")),
      error = function(e) {
        showNotification(paste("Could not start Python (", PYTHON, "): ", conditionMessage(e),
                               " - set DMS_PYTHON to your venv's python."),
                         type = "error", duration = NULL)
        NULL
      })
    if (is.null(proc)) return()
    st$stop_at <- NULL; st$killed <- FALSE; st$last_frame <- ""; st$beeped <- -1
    rv$proc <- proc; rv$id <- id; rv$source <- src_name
    has_frame(FALSE); failed_v(FALSE); fresh_v(FALSE); log_tail("")
    behavior_v("-"); alert_v(FALSE); running_v(TRUE)
    session$sendCustomMessage("frame", list(src = ""))
  })

  observeEvent(input$stop, {
    if (!running_v()) return()
    file.create(stop_file)
    st$stop_at <- Sys.time()
  })
  observeEvent(input$test_sound, session$sendCustomMessage("beep", list(go = TRUE)))
  observeEvent(input$enroll_face, {
    req(account())
    if (running_v()) return(showNotification("Stop monitoring before enrolling Face ID.",type="warning"))
    res <- tryCatch(api_request("/api/auth/face-enroll","POST",list(),token=access_token(),timeout=600),
                    error=function(e) NULL)
    if (is.null(res)) showNotification("Cannot reach the FastAPI service. Check data/logs/backend.out.",type="error",duration=NULL)
    else if (res$status != 200) showNotification(paste("Face enrollment failed:",api_error_message(res)),type="error",duration=NULL)
    else showNotification("Face ID enrolled for this account.",type="message")
  })
  observeEvent(input$logout, {
    if (running_v()) file.create(stop_file)
    if (!is.null(access_token()))
      try(api_request("/api/auth/logout","POST",list(),token=access_token()),silent=TRUE)
    account(NULL)
    access_token(NULL)
    page_view("monitor")
    behavior_v("-"); alert_v(FALSE)
  })
  session$onSessionEnded(function() {
    file.create(stop_file)
    if (!is.null(access_token()))
      try(api_request("/api/auth/logout","POST",list(),token=access_token()),silent=TRUE)
  })

  # ---- one poller: process state, newest frame, freshness ----
  observe({
    invalidateLater(400)
    p  <- isolate(rv$proc)
    id <- isolate(rv$id)
    if (is.null(id)) return()
    alive <- !is.null(p) && p$is_alive()
    running_v(alive)

    if (alive && !is.null(st$stop_at) &&
        as.numeric(difftime(Sys.time(), st$stop_at, units = "secs")) > 10) {
      st$killed <- TRUE; p$kill()          # python did not stop by itself
    }
    if (!alive) {
      status <- tryCatch(p$get_exit_status(), error = function(e) NA)
      bad <- !st$killed && !isTRUE(status == 0)
      failed_v(bad)
      if (bad) {
        out <- file.path(LOG_DIR, paste0(id, ".out"))
        ln <- if (file.exists(out)) tryCatch(readLines(out, warn = FALSE), error = function(e) character()) else character()
        log_tail(paste(tail(ln, 12), collapse = "\n"))
      }
    }

    frames <- list.files(LIVE_DIR, pattern = paste0("^frame_", id, "_[0-9]+[.]jpg$"))
    if (length(frames)) {
      n <- as.numeric(sub(".*_([0-9]+)[.]jpg$", "\\1", frames))
      newest <- frames[which.max(n)]
      has_frame(TRUE)
      if (!identical(newest, st$last_frame)) {
        st$last_frame <- newest
        session$sendCustomMessage("frame", list(src = paste0("live/", newest)))
      }
    }

    csv <- file.path(LOG_DIR, paste0(id, ".csv"))
    fresh_v(alive && file.exists(csv) &&
              as.numeric(difftime(Sys.time(), file.mtime(csv), units = "secs")) < 5)
  })

  # ---- analysis data: only changes when the CSV changes ----
  csv_path <- function() if (is.null(rv$id)) NULL else file.path(LOG_DIR, paste0(rv$id, ".csv"))
  events <- reactivePoll(
    1000, session,
    checkFunc = function() {
      f <- csv_path()
      if (is.null(f)) return("none")
      fi <- file.info(f)
      paste(f, fi$size, fi$mtime)
    },
    valueFunc = function() { f <- csv_path(); if (is.null(f)) NULL else read_safe(f) }
  )

  dash_refresh <- reactiveVal(0L)
  dashboard_data <- reactivePoll(
    3000, session,
    checkFunc = function() {
      if (is.null(access_token())) return("signed-out")
      dash_refresh()
      x <- tryCatch(api_request("/api/dashboard/sessions",token=access_token()),error=function(e) NULL)
      if (is.null(x) || x$status != 200) return("backend-unavailable")
      rows <- x$data$sessions
      if (is.data.frame(rows) && nrow(rows))
        paste(rows$session_id,rows$seconds,rows$ended_at,collapse="|")
      else "no-sessions"
    },
    valueFunc = function() {
      if (is.null(access_token())) return(NULL)
      summary <- tryCatch(api_request("/api/dashboard/summary",token=access_token()),error=function(e) NULL)
      sessions <- tryCatch(api_request("/api/dashboard/sessions",token=access_token()),error=function(e) NULL)
      if (is.null(summary) || summary$status != 200 || is.null(sessions) || sessions$status != 200)
        return(list(summary=NULL,sessions=NULL))
      rows <- sessions$data$sessions
      if (!is.data.frame(rows) && length(rows)) rows <- tryCatch(as.data.frame(rows),error=function(e) NULL)
      list(summary=summary$data,sessions=rows)
    }
  )

  observe({
    d <- dashboard_data()
    rows <- if (is.null(d)) NULL else d$sessions
    if (is.null(rows) || !is.data.frame(rows) || !nrow(rows)) {
      updateSelectInput(session,"dash_session",choices=c("No recorded sessions"=""),selected="")
      return()
    }
    labels <- sprintf("%s | %s min | %s",rows$started_at,
                      round(as.numeric(rows$seconds)/60,1),rows$session_id)
    choices <- stats::setNames(as.character(rows$session_id),labels)
    previous <- isolate(input$dash_session)
    selected <- if (!is.null(previous) && previous %in% choices) previous else as.character(rows$session_id[1])
    updateSelectInput(session,"dash_session",choices=choices,selected=selected)
  })

  selected_session <- reactive({
    d <- dashboard_data()
    if (is.null(d) || is.null(d$sessions) || !is.data.frame(d$sessions) || !nrow(d$sessions) ||
        is.null(input$dash_session) || !nzchar(input$dash_session)) return(NULL)
    i <- match(input$dash_session,as.character(d$sessions$session_id))
    if (is.na(i)) NULL else d$sessions[i,,drop=FALSE]
  })
  selected_events <- reactivePoll(
    2000, session,
    checkFunc = function() paste(isolate(input$dash_session), isolate(dash_refresh()), sep="|"),
    valueFunc = function() {
      if (is.null(access_token()) || is.null(input$dash_session) || !nzchar(input$dash_session)) return(NULL)
      path <- paste0("/api/dashboard/events?limit=2000&session_id=",URLencode(input$dash_session,reserved=TRUE))
      x <- tryCatch(api_request(path,token=access_token()),error=function(e) NULL)
      if (is.null(x) || x$status != 200) return(NULL)
      rows <- x$data$events
      if (!is.data.frame(rows) && length(rows)) rows <- tryCatch(as.data.frame(rows),error=function(e) NULL)
      if (is.data.frame(rows) && nrow(rows)) rows[rev(seq_len(nrow(rows))),,drop=FALSE] else NULL
    }
  )

  output$dash_total_minutes <- renderText({
    d <- dashboard_data(); if (is.null(d) || is.null(d$summary)) return("-")
    paste(round(as.numeric(d$summary$monitoring_seconds)/60,1),"min")
  })
  output$dash_total_warnings <- renderText({
    d <- dashboard_data(); if (is.null(d) || is.null(d$summary)) return("-")
    d$summary$warning_seconds
  })
  output$dash_total_sessions <- renderText({
    d <- dashboard_data(); if (is.null(d) || is.null(d$sessions) || !is.data.frame(d$sessions)) return("0")
    nrow(d$sessions)
  })
  session_metric <- function(column) {
    x <- selected_session()
    if (is.null(x)) return("-")
    value <- suppressWarnings(as.numeric(x[[column]][1]))
    if (!is.finite(value)) "0" else as.character(value)
  }
  output$dash_duration <- renderText({
    x <- selected_session(); if (is.null(x)) "-" else paste(round(as.numeric(x$seconds[1])/60,1),"min")
  })
  output$dash_warnings <- renderText({ session_metric("warning_seconds") })
  output$dash_lookaway <- renderText({ session_metric("lookaway_seconds") })
  output$dash_phone <- renderText({ session_metric("phone_seconds") })
  output$dash_eating <- renderText({ session_metric("eating_seconds") })
  output$dash_drowsy <- renderText({ session_metric("drowsy_seconds") })
  output$dash_session_heading <- renderUI({
    x <- selected_session()
    if (is.null(x)) return(div(class="alert alert-secondary","No saved session is available yet. Finish a monitoring session, then refresh this page."))
    div(class="alert alert-info", tags$b("Session started: "),x$started_at[1],
        tags$br(),tags$b("Input: "),x$source[1],
        tags$br(),tags$b("Session ID: "),x$session_id[1])
  })
  output$dash_sessions_tbl <- renderDT({
    d <- dashboard_data(); rows <- if (is.null(d)) NULL else d$sessions
    if (is.null(rows) || !is.data.frame(rows) || !nrow(rows)) rows <- data.frame(note="No recorded sessions yet")
    datatable(rows,rownames=FALSE,options=list(pageLength=10,scrollX=TRUE))
  })
  output$dash_events_tbl <- renderDT({
    d <- selected_events()
    if (is.null(d) || !nrow(d)) d <- data.frame(note="No event details recorded for this session")
    datatable(d,rownames=FALSE,options=list(pageLength=12,scrollX=TRUE))
  })
  output$dash_plot <- renderPlot({
    d <- selected_events()
    if (is.null(d) || !nrow(d)) { msg_plot("Choose a session with recorded data."); return() }
    labels <- rep("Other warning",nrow(d))
    labels[grepl("LOOK AWAY",d$behavior,ignore.case=TRUE)] <- "Look away"
    labels[grepl("Phone",d$behavior,ignore.case=TRUE) | d$phone_detected==1] <- "Phone near face"
    labels[grepl("eating",d$behavior,ignore.case=TRUE) | d$eating_detected==1] <- "Possible eating"
    labels[grepl("Drowsy",d$behavior,ignore.case=TRUE)] <- "Drowsiness"
    counts <- sort(table(labels),decreasing=TRUE)
    par(mar=c(5,9,2,1),bg=NA,fg="grey70",col.axis="grey70")
    barplot(counts,horiz=TRUE,las=1,col="#2f9e8f",xlab="Recorded seconds",main="Warnings and detected behaviors")
  },bg="transparent")

  observe({
    d <- events()
    if (is.null(d)) { behavior_v("-"); alert_v(FALSE); return() }
    l <- d[nrow(d), ]
    a <- isTRUE(suppressWarnings(as.numeric(l$alert)) == 1)
    behavior_v(as.character(l$behavior))
    alert_v(a)
    sec <- suppressWarnings(as.numeric(l$second))
    if (a && isTRUE(isolate(input$sound)) && !isTRUE(sec == st$beeped)) {
      st$beeped <- sec
      session$sendCustomMessage("beep", list(go = TRUE))
    }
  })

  # ---- value boxes / banner ----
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
    if (is.null(d)) "0" else as.character(sum(suppressWarnings(as.numeric(d$alert)) == 1, na.rm = TRUE))
  })
  output$banner <- renderUI({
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

  # ---- plot ----
  msg_plot <- function(txt) {
    par(mar = c(0, 0, 0, 0), bg = NA)
    plot.new()
    text(0.5, 0.5, txt, col = "grey70")
  }
  output$ear_plot <- renderPlot({
    d <- events()
    if (is.null(d)) return(msg_plot("Start monitoring to see analysis."))
    d <- tail(d, 60)
    d$ear_mean <- suppressWarnings(as.numeric(d$ear_mean))
    d$second   <- suppressWarnings(as.numeric(d$second))
    d$alert    <- suppressWarnings(as.numeric(d$alert))
    d <- d[is.finite(d$ear_mean) & is.finite(d$second), ]
    if (!nrow(d)) return(msg_plot("No face samples yet."))
    par(mar = c(3.5, 4, 1, 1), bg = NA, fg = "grey70",
        col.axis = "grey70", col.lab = "grey70")
    plot(d$second, d$ear_mean, type = "b", pch = 16, cex = 0.6, lwd = 2, col = "#3498db",
         xlab = "Second", ylab = "EAR (mean)", ylim = c(0, max(0.4, d$ear_mean)))
    a <- d[!is.na(d$alert) & d$alert == 1, ]
    if (nrow(a)) points(a$second, a$ear_mean, pch = 19, col = "red", cex = 1.5)
  }, bg = "transparent")

  # ---- tables: update data in place (no re-render, no flicker) ----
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

  sessions <- reactivePoll(
    3000, session,
    checkFunc = function() { fi <- file.info(SESSIONS); paste(fi$size, fi$mtime) },
    valueFunc = function() {
      d <- read_safe(SESSIONS)
      if (is.null(d)) data.frame(note = "No finished sessions yet") else d[rev(seq_len(nrow(d))), , drop = FALSE]
    }
  )
  output$sessions_tbl <- renderDT(
    datatable(sessions(), rownames = FALSE, options = list(dom = "tp", pageLength = 8))
  )

  output$session_info <- renderUI({
    d <- events()
    tagList(
      p(strong("Session: "),  if (is.null(rv$id)) "-" else rv$id),
      p(strong("Duration: "), if (is.null(d)) "0 s" else paste(nrow(d), "s")),
      p(strong("Source: "),   rv$source),
      p(strong("Account: "), if (is.null(account())) "-" else account()$username),
      p(tags$small(class = "text-muted", "Python: ", PYTHON))
    )
  })
}

onStop(function() {
  if (isTRUE(API_OWNED) && !is.null(API_PROCESS) && API_PROCESS$is_alive())
    try(API_PROCESS$kill(),silent=TRUE)
})
shinyApp(ui, server)
