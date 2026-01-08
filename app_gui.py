import subprocess
from flask import Flask, render_template
import os
import signal

app = Flask(__name__)

# Global variable to hold the process instance
current_process = None

# Route for the main page
@app.route('/')
def index():
    return render_template('index.html')

# Route to start the face mask detection
@app.route('/start_detection')
def start_detection():
    global current_process
    if current_process is None or current_process.poll() is not None:
        # Start the face mask detection process
        current_process = subprocess.Popen(["python", "app.py"])  # Adjust the script name if needed
        message = "Face Mask Detection has started!"
    else:
        message = "Face Mask Detection is already running."
    return render_template('index.html', message=message)

# Route to stop the face mask detection
@app.route('/stop_detection')
def stop_detection():
    global current_process
    if current_process is not None:
        current_process.terminate()  # Terminate the process
        current_process = None  # Reset the process variable
        message = "Face Mask Detection has been stopped."
    else:
        message = "No detection process is running."
    return render_template('index.html', message=message)

if __name__ == '__main__':
    app.run(debug=True)