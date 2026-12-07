FROM python:3.11-slim

# Definimos la carpeta de trabajo dentro del contenedor
WORKDIR /app

# Instalamos ffmpeg para poder trabajar con archivos de audio y video
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

# Copiamos el archivo de dependencias desde tu computadora al contenedor
COPY requirements.txt .

# Instalamos las librerías que pusiste en requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
