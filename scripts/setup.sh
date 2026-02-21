#!/bin/bash

# Setup script for Autonomous Research Agent

echo "Setting up Autonomous Research Agent..."

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Install dependencies
echo "Installing dependencies with pip..."
pip install -r requirements.txt

# Copy environment file
if [ ! -f .env ]; then
    cp .env.example .env
    echo "Created .env file. Please update with your configuration."
fi

# Run database migrations
echo "Running database migrations..."
alembic upgrade head

echo "Setup complete!"

