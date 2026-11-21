#!/bin/bash
set -e

echo "Compiling enterprise source code packages via Maven..."
mvn clean compile

echo "Launching Modular RAG Cache Pipeline Application..."

MAVEN_OPTS="-agentlib:jdwp=transport=dt_socket,server=y,suspend=y,address=*:5005" \
    mvn exec:java -Dexec.mainClass="com.enterprise.ragcache.Main" -Dexec.args="$@"
