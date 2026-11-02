---
title: Back up an etcd cluster
---

{{% heading "prerequisites" %}}

You need etcdctl installed and access to the etcd endpoints of the control plane.

## Built-in snapshot

Run etcdctl snapshot save with the endpoint and certificates to write a snapshot file to disk.
Keep the snapshot somewhere outside the cluster so a disaster does not take it with the data.
