---
title: Pods
content_type: concept
weight: 10
---

<!-- overview -->

_Pods_ are the smallest deployable units of computing that you can create and manage in Kubernetes.
A Pod is a group of one or more {{< glossary_tooltip text="containers" term_id="container" >}}
with shared storage and network resources.

## Init containers

Init containers run to completion before the app containers start. Use them for setup work
such as waiting for a database or cloning a git repository into a shared volume.

## Example manifest

```yaml
# This comment is code, not a heading
apiVersion: v1
kind: Pod
metadata:
  name: nginx
```

{{< note >}}
You need a container runtime on each node so that Pods can run there.
{{< /note >}}
