#!/usr/bin/env bash
set -e

echo "Criando ou acessando a pasta do curso Deep_Agents..."
mkdir -p "$HOME/Deep_Agents"
cd "$HOME/Deep_Agents"

if [ ! -d ".venv" ]; then
  echo "Criando ambiente virtual com uv..."
  uv venv
fi

echo "Ativando o ambiente virtual..."
source .venv/bin/activate

echo "Instalando dependencias do modulo 08 com uv pip install..."
uv pip install -r Modulo_08_*/requisitos_modulo_08.txt || uv pip install -r Modulo_08_*/requisitos_modulo_08.txt

echo "Instalacao concluida para o modulo 08."
echo "Para iniciar o Jupyter Lab, use:"
echo "  cd $HOME/Deep_Agents"
echo "  source .venv/bin/activate"
echo "  jupyter lab"
