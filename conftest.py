import os
import tempfile

# Set before any test imports the app, so tests never touch a real database.
os.environ["DB_PATH"] = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ["ADMIN_PASSWORD"] = "pw"
os.environ["SECRET_KEY"] = "k"
