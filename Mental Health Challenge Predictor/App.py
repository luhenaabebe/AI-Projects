from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import os
from werkzeug.utils import secure_filename
from main import main1

app = Flask(__name__)
CORS(app)  # Enable CORS for all domains on all routes

# Folder where uploaded CSVs will be saved
UPLOAD_FOLDER = os.path.join(os.getcwd(), 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
# Only allow CSV files
ALLOWED_EXTENSIONS = {'csv'}


def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    """Serve the index.html file."""
    return send_from_directory(os.getcwd(), 'index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    # Ensure upload directory exists
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and allowed_file(file.filename):
        # Remove all existing files in upload folder
        for existing in os.listdir(app.config['UPLOAD_FOLDER']):
            try:
                os.remove(os.path.join(app.config['UPLOAD_FOLDER'], existing))
            except Exception:
                pass

        filename = secure_filename(file.filename)
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)

        try:
            file.save(save_path)
            counts = main1(save_path)  # Get the counts dictionary
            return jsonify({'filename': filename, 'counts': counts}), 200
        except Exception as e:
            return jsonify({'error': f'Could not process file: {str(e)}'}), 500

    return jsonify({'error': 'Invalid file type'}), 400


if __name__ == '__main__':
    # Run the Flask development server
    app.run(host='0.0.0.0', port=5000, debug=True)
