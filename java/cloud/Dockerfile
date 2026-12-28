FROM maven:3.9.11-eclipse-temurin-21 AS build
WORKDIR /workspace
COPY . .
ARG MODULE=solace-gateway
RUN if [ "$MODULE" = "solace-legacy" ]; then \
      mvn -B -f pom.xml package -Dmaven.test.skip=true && cp target/solaceai-0.1.0.jar /app.jar; \
    else \
      mvn -B -f cloud/pom.xml -pl "$MODULE" -am package -Dmaven.test.skip=true && \
      cp "cloud/$MODULE/target/$MODULE-0.1.0.jar" /app.jar; \
    fi

FROM eclipse-temurin:21-jre
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN mkdir -p /app/data && chown -R 10001:10001 /app
COPY --from=build /app.jar /app/app.jar
COPY cloud/start.sh /app/start.sh
ENV HOME=/tmp
USER 10001:10001
ENTRYPOINT ["/app/start.sh"]
