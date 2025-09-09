#!/usr/bin/env python3
"""
Medical AI Agent Application Launcher

This script starts both the FastAPI server and Streamlit UI for the Medical AI Agent.
It provides a unified entry point to launch the complete application stack.

Usage:
 python app.py [options]

Options:
 --api-only Start only the API server
 --ui-only Start only the Streamlit UI
 --api-port API server port (default: 8000)
 --ui-port Streamlit UI port (default: 8501)
 --no-browser Don't open browser automatically
"""

import os
import sys
import time
import signal
import subprocess
import threading
import argparse
import webbrowser
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configuration
DEFAULT_API_PORT = 8000
DEFAULT_UI_PORT = 8501
STARTUP_DELAY = 3 # seconds to wait for API to start before launching UI

# Global process references for cleanup
api_process = None
ui_process = None

def signal_handler(sig, frame):
    """Handle shutdown signals gracefully"""
    print("\n🛑 Shutting down Medical AI Agent...")
    cleanup_processes()
    sys.exit(0)

def cleanup_processes():
    """Clean up running processes"""
    global api_process, ui_process
    
    if ui_process:
        print("📱 Stopping Streamlit UI...")
        try:
            ui_process.terminate()
            ui_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            ui_process.kill()
        except Exception as e:
            print(f"Warning: Error stopping UI process: {e}")
    
    if api_process:
        print("🔧 Stopping API server...")
        try:
            api_process.terminate()
            api_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            api_process.kill()
        except Exception as e:
            print(f"Warning: Error stopping API process: {e}")

def check_environment():
    """Check if required environment variables are set"""
    required_vars = ["AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY"]
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        print("❌ Missing required environment variables:")
        for var in missing_vars:
            print(f" - {var}")
        print("\n💡 Please set the following environment variables:")
        print(" - AZURE_OPENAI_ENDPOINT: Your Azure OpenAI endpoint URL")
        print(" - AZURE_OPENAI_API_KEY: Your Azure OpenAI API key")
        print(" - AZURE_OPENAI_DEPLOYMENT: Your GPT-4o deployment name (optional)")
        print("\n📄 You can set these in a .env file in the project root directory.")
        return False
    
    return True

def check_dependencies():
    """Check if required packages are installed"""
    required_packages = [
        'fastapi',
        'uvicorn',
        'streamlit',
        'langchain_openai',
        'langgraph',
        'reportlab'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required Python packages:")
        for package in missing_packages:
            print(f" - {package}")
        print(f"\n💡 Install missing packages with:")
        print(f" pip install {' '.join(missing_packages)}")
        return False
    
    return True

def start_api_server(port=DEFAULT_API_PORT):
    """Start the FastAPI server"""
    global api_process
    
    print(f"🔧 Starting API server on port {port}...")
    
    try:
        api_process = subprocess.Popen([
            sys.executable, "-m", "uvicorn", 
            "src.agent_api:app",
            "--host", "0.0.0.0",
            "--port", str(port),
            "--reload"
        ], 
        stdout=subprocess.PIPE, 
        stderr=subprocess.PIPE,
        text=True
        )
        
        # Give the API server time to start
        time.sleep(2)
        
        # Check if process is still running
        if api_process.poll() is None:
            print(f"✅ API server started successfully!")
            print(f" 📍 API URL: http://localhost:{port}")
            print(f" 📚 API Docs: http://localhost:{port}/docs")
            return True
        else:
            print("❌ API server failed to start")
            return False
    except Exception as e:
        print(f"❌ Failed to start API server: {e}")
        return False

def start_streamlit_ui(port=DEFAULT_UI_PORT, open_browser=True):
    """Start the Streamlit UI"""
    global ui_process
    
    print(f"📱 Starting Streamlit UI on port {port}...")
    
    try:
        # Build the streamlit command
        cmd = [
            sys.executable, "-m", "streamlit", "run", 
            "src/ui_streamlit.py",
            "--server.port", str(port),
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false"
        ]
        
        ui_process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE, 
            stderr=subprocess.PIPE,
            text=True
        )
        
        # Give Streamlit time to start
        time.sleep(3)
        
        # Check if process is still running
        if ui_process.poll() is None:
            ui_url = f"http://localhost:{port}"
            print(f"✅ Streamlit UI started successfully!")
            print(f" 📍 UI URL: {ui_url}")
            
            if open_browser:
                print(f"🌐 Opening browser...")
                webbrowser.open(ui_url)
            
            return True
        else:
            print("❌ Streamlit UI failed to start")
            return False
        
    except Exception as e:
        print(f"❌ Failed to start Streamlit UI: {e}")
        return False

def monitor_processes():
    """Monitor running processes and restart if needed"""
    global api_process, ui_process
    
    while True:
        try:
            # Check API process
            if api_process and api_process.poll() is not None:
                print("⚠️ API server process stopped unexpectedly")
                break
            
            # Check UI process 
            if ui_process and ui_process.poll() is not None:
                print("⚠️ Streamlit UI process stopped unexpectedly")
                break
            
            time.sleep(5) # Check every 5 seconds
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error monitoring processes: {e}")
            break

def main():
    """Main application launcher"""
    parser = argparse.ArgumentParser(
        description="Medical AI Agent Application Launcher",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument("--api-only", action="store_true", 
        help="Start only the API server")
    parser.add_argument("--ui-only", action="store_true", 
        help="Start only the Streamlit UI")
    parser.add_argument("--api-port", type=int, default=DEFAULT_API_PORT,
        help=f"API server port (default: {DEFAULT_API_PORT})")
    parser.add_argument("--ui-port", type=int, default=DEFAULT_UI_PORT,
        help=f"Streamlit UI port (default: {DEFAULT_UI_PORT})")
    parser.add_argument("--no-browser", action="store_true",
        help="Don't open browser automatically")
    
    args = parser.parse_args()
    
    # Set up signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    print("🏥 Medical AI Agent - Application Launcher")
    print("=" * 50)
    
    # Pre-flight checks
    print("🔍 Running pre-flight checks...")
    
    if not check_environment():
        sys.exit(1)
    
    if not check_dependencies():
        sys.exit(1)
    
    print("✅ Pre-flight checks passed!")
    print()
    
    # Start services based on arguments
    services_started = 0
    
    if args.ui_only:
        print("📱 Starting Streamlit UI only...")
        if start_streamlit_ui(args.ui_port, not args.no_browser):
            services_started += 1
    elif args.api_only:
        print("🔧 Starting API server only...")
        if start_api_server(args.api_port):
            services_started += 1
    else:
        print("🚀 Starting full Medical AI Agent stack...")
        
        # Start API server first
        if start_api_server(args.api_port):
            services_started += 1
        
        # Wait a bit for API to be ready
        print(f"⏳ Waiting {STARTUP_DELAY} seconds for API to be ready...")
        time.sleep(STARTUP_DELAY)
        
        # Start Streamlit UI
        if start_streamlit_ui(args.ui_port, not args.no_browser):
            services_started += 1
    
    if services_started == 0:
        print("❌ No services started successfully. Exiting...")
        sys.exit(1)
    
    print()
    print("🎉 Medical AI Agent is ready!")
    print("=" * 50)
    
    if not args.api_only and not args.ui_only:
        print("📍 Available Services:")
        print(f" 🔧 API Server: http://localhost:{args.api_port}")
        print(f" 📚 API Docs: http://localhost:{args.api_port}/docs")
        print(f" 📱 Streamlit UI: http://localhost:{args.ui_port}")
    elif args.api_only:
        print(f" 🔧 API Server: http://localhost:{args.api_port}")
        print(f" 📚 API Docs: http://localhost:{args.api_port}/docs")
    elif args.ui_only:
        print(f" 📱 Streamlit UI: http://localhost:{args.ui_port}")
    
    print()
    print("💡 Tips:")
    print(" - Use Ctrl+C to stop all services")
    print(" - Check the API docs for programmatic access")
    print(" - Use the Streamlit UI for interactive analysis")
    print()
    
    try:
        # Monitor processes and keep the main thread alive
        monitor_processes()
    except KeyboardInterrupt:
        pass
    finally:
        cleanup_processes()

if __name__ == "__main__":
    main()

