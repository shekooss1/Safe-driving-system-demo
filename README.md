# Safe Driving System (DMS) - v2

Python camera pipeline + FastAPI backend + R Shiny GUI. Everything is stored in `data/dms.sqlite3` (no CSV).

## What changed
- Accounts: register/login with email + password. Each driver gets a permanent ID (DRV-000001...).
- Face ID: enrolling links your face to your account; one face can belong to only one account. Face login signs you into that account.
- Location: browser GPS (or manual lat/lon) is saved to the DB per second and as the session start point.
- Database only: sessions, events, locations. Old databases are upgraded automatically.
- Dashboard (4 tabs): Overview, Session viewer (Previous/Next, dropdown, ordering), Statistics, Evaluation (confusion matrix, accuracy, precision, recall).
- Alarm fix: high blink rate now raises the alarm; saved state is "Drowsy" whenever drowsiness caused it.

## Install the files
Copy app.py, backend.py, storage.py, faceid.py, app.R into your dms/ folder (replace old ones).

## Run
1. python -m pip install -r requirements.txt -r requirements-backend.txt
   (+ requirements-objects.txt and requirements-faceid.txt for phone/eating and Face ID)
2. In R: install.packages(c("shiny","bslib","DT","RcppTOML","processx","httr2"))
3. In R, working directory = project folder: shiny::runApp("dms", launch.browser = TRUE)
   Use Chrome/Edge (not the RStudio viewer) and click Allow for location.
4. Create account -> Enroll Face ID (monitoring stopped) -> Start monitoring -> Stop -> Open analytics dashboard.
