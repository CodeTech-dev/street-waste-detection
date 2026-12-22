One caveat to have the agent check: my dashboard serves static files/templates, ensure COPY . . in the Dockerfile includes the templates/ and static/ directories, and that Jinja2 is in requirements-runtime.txt (it is, per the earlier list). If any import in dashboard/main.py pulls in torch or ultralytics, that needs to be moved out before building — the runtime image shouldn't contain them.

