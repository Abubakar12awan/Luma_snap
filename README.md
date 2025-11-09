# Lumashape 🔲

Lumashape is a computer vision tool that converts input images into DXF files with accurate dimensions using OpenCV. The tool provides options for customizing offset, finger cuts, rectangular boundaries, and generates both visual and CAD outputs.

## 📋 Overview

Lumashape processes images and generates:
- 3 processed images showing different stages
- 1 DXF file with actual dimensions
- Customizable parameters for manufacturing needs

## 📁 Project Structure

```
Lumashape_Github/
├── app.py                        # Gradio web interface
├── api_server.py                 # FastAPI implementation
├── requirements.txt              # Project dependencies
├── paper_detector.pt             # Model weights
├── u2netp.pth                   # U2Net model weights
├── u2net.py                     # U2Net model implementation
├── scalingtestupdated.py        # Scaling utilities
```

## 🚀 Quick Start

### Prerequisites

- Python 3.x
- Virtual Environment (recommended)
- GPU support (optional, but recommended)

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Lumashape_Github
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate   # Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### 🎯 Running the Application

#### Gradio Web Interface
Run the web interface using:
```bash
python app.py
```

## 🛠️ Features

- **Image to DXF Conversion**: Convert images to DXF format with precise measurements
- **Customizable Parameters**:
  - Offset adjustment
  - Finger cut specifications
  - Paper selection
- **Multiple Outputs**:
  - 3 processed images showing different stages
  - 1 DXF file with actual dimensions
- **Web Interface**: User-friendly Gradio interface
- **API Access**: FastAPI endpoints for integration

## 📊 Usage

1. **Via Web Interface**:
   - Upload an image
   - Adjust parameters:
     - Set offset values
     - Configure finger cuts
     - Select Paper size
   - Process image
   - Download results

2. **Via API**:
   - Send POST request to the appropriate endpoint
   - Receive processed images and DXF file

## 🔧 Configuration

### Model Files
Ensure these files are present in the root directory:
- `paper_detector.pt`
- `u2netp.pth`
- `YOLO v8`
