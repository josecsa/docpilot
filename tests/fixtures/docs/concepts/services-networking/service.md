---
title: Service
---

A Service exposes a network application running as one or more Pods. The kube-proxy
component programs the node so traffic to the Service reaches a healthy backend Pod.

## Service types

ClusterIP exposes the Service on a cluster-internal IP. NodePort exposes it on each node's IP
at a static port. LoadBalancer asks the cloud provider for an external load balancer.
See [the DNS page]({{< ref "/docs/concepts/services-networking/dns-pod-service" >}}) for names.
