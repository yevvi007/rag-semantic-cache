#!/bin/bash
set -e

echo "Compiling enterprise source code packages via Maven..."
mvn clean compile

echo "Launching Modular RAG Cache Pipeline Application..."
# Executes your specific Main orchestration class securely
mvn exec:java -Dexec.mainClass="com.enterprise.ragcache.Main" -Dexec.args="$@"
