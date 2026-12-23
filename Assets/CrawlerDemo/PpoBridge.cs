using System;
using System.Collections;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgentsExamples;

// The trainer supplies -ppoPort. Manual stepping keeps all arenas in sync.
public sealed class PpoBridge : MonoBehaviour
{
    CrawlerAgent[] agents;
    int port;
    const int Horizon = 64;
    const int Repeat = 5;
    const float Distance = 12f;
    public static bool Install(MonoBehaviour viewer)
    {
        var args = Environment.GetCommandLineArgs();
        int i = Array.IndexOf(args, "-ppoPort");
        if (i < 0) return false;
        var bridge = new GameObject("PPO bridge").AddComponent<PpoBridge>();
        bridge.port = int.Parse(args[i + 1]);
        bridge.agents = FindObjectsByType<CrawlerAgent>();
        Array.Sort(bridge.agents, (a,b) => {
            int x = a.transform.position.x.CompareTo(b.transform.position.x);
            return x != 0 ? x : a.transform.position.z.CompareTo(b.transform.position.z);
        });
        foreach (var a in bridge.agents)
        {
            a.enabled = false;
            var requester = a.GetComponent<DecisionRequester>();
            if (requester) requester.enabled = false;
        }
        viewer.gameObject.SetActive(false);
        Physics.simulationMode = SimulationMode.Script;
        return true;
    }

    sealed class Arena
    {
        readonly CrawlerAgent agent;
        readonly JointDriveController drive;
        readonly Rigidbody body;
        readonly Transform[] feet;
        readonly float[] action = new float[20];
        readonly Vector3 origin;
        Vector3 goal;
        public Vector3 Goal => goal;
        public float reward, progress, upright;
        public Arena(CrawlerAgent a)
        {
            agent = a;
            drive = a.GetComponent<JointDriveController>();
            if (drive.bodyPartsList.Count != 0) throw new Exception("Policy already initialized");
            // Reuse the original Crawler joint setup and action mapping without starting a policy.
            a.Initialize();
            // The target for this exercise is a coordinate, without a physical collider.
            foreach (var target in a.transform.parent.GetComponentsInChildren<TargetController>())
                target.gameObject.SetActive(false);
            foreach (var p in drive.bodyPartsList)
            {
                p.groundContact.agentDoneOnGroundContact = false;
                p.groundContact.penalizeGroundContact = false;
                p.rb.solverIterations = p.rb.solverVelocityIterations = 12;
            }
            body = a.body.GetComponent<Rigidbody>();
            origin = body.position;
            feet = new[]{a.leg0Lower,a.leg1Lower,a.leg2Lower,a.leg3Lower};
        }
        public void Reset(System.Random rng)
        {
            foreach (var p in drive.bodyPartsList) p.Reset(p);
            float yaw = (float)(rng.NextDouble()*20-10);
            goal = origin + Quaternion.Euler(0,yaw,0)*Vector3.forward*Distance;
            reward = progress = upright = 0;
        }
        float Remaining()
        {
            var d = goal-body.position;
            d.y = 0;
            return d.magnitude;
        }
        public void Apply(BinaryReader r)
        {
            for (int i=0; i<action.Length; i++)
            {
                float x = r.ReadSingle();
                if (!float.IsFinite(x)) throw new Exception("Invalid action");
                action[i] = Mathf.Clamp(x,-1,1);
            }
            agent.OnActionReceived(new ActionBuffers(new ActionSegment<float>(action),ActionSegment<int>.Empty));
        }
        public void Score()
        {
            float next = Distance-Remaining();
            upright = Mathf.Clamp01(agent.body.up.y);
            reward = next-progress + 0.015f*upright;
            progress = next;
        }
        static void Vec(BinaryWriter w, Vector3 v)
        {
            w.Write(v.x); w.Write(v.y); w.Write(v.z);
        }
        public void Send(BinaryWriter w, int step)
        {
            w.Write(reward); w.Write(progress); w.Write(upright);
            Vec(w,agent.body.forward); Vec(w,agent.body.up);
            Vec(w,body.linearVelocity/5f); Vec(w,body.angularVelocity/10f);
            foreach (var foot in feet)
            {
                Vec(w,(foot.position-body.position)/2f);
                w.Write(drive.bodyPartsDict[foot].groundContact.touchingGround ? 1f : 0f);
            }
            var d = (goal-body.position)/Distance;
            w.Write(d.x); w.Write(d.z);
            float phase = step*(2f*Mathf.PI/10);
            w.Write(Mathf.Sin(phase)); w.Write(Mathf.Cos(phase));
        }
    }
    bool watch;
    int episode, frame;
    Arena focus;
    Transform marker;
    DirectionIndicator indicator;
    string capture;
    void SetView()
    {
        Time.timeScale = 0;
        Application.runInBackground = true;
        var camera = Camera.main;
        foreach (var b in camera.GetComponents<MonoBehaviour>()) b.enabled = false;
        var center = agents[0].body.position + Vector3.forward*6f;
        camera.transform.position = center + new Vector3(12,8,-3);
        camera.transform.LookAt(center);
        camera.fieldOfView = 51;
        camera.rect = new Rect(0,0,1,1);
        indicator = agents[0].GetComponentInChildren<DirectionIndicator>();
        marker = agents[0].transform.parent.GetComponentInChildren<TargetController>(true).transform;
        foreach (var c in marker.GetComponentsInChildren<Collider>(true)) c.enabled = false;
        foreach (var rb in marker.GetComponentsInChildren<Rigidbody>(true)) rb.isKinematic = true;
        marker.GetComponent<TargetController>().enabled = false;
        marker.gameObject.SetActive(true);
    }
    void OnGUI()
    {
        if (!watch || focus==null) return;
        var scale = Mathf.Min(Screen.width/1100f, Screen.height/640f);
        GUI.matrix = Matrix4x4.Scale(new Vector3(scale,scale,1));
        var title = new GUIStyle(GUI.skin.label) {fontSize=24,fontStyle=FontStyle.Bold};
        var body = new GUIStyle(GUI.skin.label) {fontSize=18};
        GUI.color=new Color(.03f,.07f,.13f,.95f);
        GUI.DrawTexture(new Rect(18,18,448,109),Texture2D.whiteTexture);
        GUI.color=Color.white;
        GUI.Label(new Rect(36,26,420,34),episode==1 ? "01   Before training" : "02   After PPO training",title);
        GUI.Label(new Rect(36,61,420,28),$"Goal distance    {Distance-focus.progress:F2}    /    {Distance:F0} units",body);
        GUI.Label(new Rect(36,88,420,28),$"Windows on Arm    /    PyTorch CPU    /    {frame:D2} of {Horizon}",body);
    }
    void SaveCamera()
    {
        var cam=Camera.main;
        var prev=RenderTexture.active;
        var target=RenderTexture.GetTemporary(960,540,24);
        var tex=new Texture2D(960,540,TextureFormat.RGB24,false);
        cam.targetTexture=target;
        cam.Render();
        RenderTexture.active=target;
        tex.ReadPixels(new Rect(0,0,960,540),0,0);
        tex.Apply();
        cam.targetTexture=null;
        RenderTexture.active=prev;
        RenderTexture.ReleaseTemporary(target);
        File.WriteAllBytes(Path.Combine(capture,$"phase-{episode}.png"),tex.EncodeToPNG());
        Destroy(tex);
    }
    IEnumerator Start()
    {
        var iter=Loop();
        using var loop = iter as IDisposable;
        while (true)
        {
            bool more;
            try { more=iter.MoveNext(); }
            catch (Exception e) { Debug.LogException(e); Application.Quit(1); yield break; }
            if (!more) break;
            yield return iter.Current;
        }
        Application.Quit(0);
    }
    IEnumerator Loop()
    {
            var args=Environment.GetCommandLineArgs();
            watch=Array.IndexOf(args,"-ppoWatch")>=0;
            int ci=Array.IndexOf(args,"-ppoCapture");
            if (ci>=0) capture=args[ci+1];
            var arenas = Array.ConvertAll(agents, a => new Arena(a));
            string arch = RuntimeInformation.ProcessArchitecture.ToString();
            Debug.Log($"PPO player {arch}, arenas={arenas.Length}, dt={Time.fixedDeltaTime}, gravity={Physics.gravity}");
            if (arch != "Arm64" || arenas.Length == 0) throw new Exception("Expected ARM64 Crawler");
            if(watch) {focus=arenas[0]; SetView();}
            using var client = new TcpClient {NoDelay=true, ReceiveTimeout=120000, SendTimeout=120000};
            client.Connect(IPAddress.Loopback,port);
            using var stream = client.GetStream();
            using var reader = new BinaryReader(stream);
            using var output = new BufferedStream(stream,65536);
            using var w = new BinaryWriter(output);
            w.Write(0x41524D36); w.Write(arenas.Length); w.Write(Horizon); w.Write(Repeat); w.Write(Time.fixedDeltaTime); w.Flush();
            int step = Horizon;
            while (true)
            {
                int cmd = reader.ReadInt32();
                if (cmd == 0) break;
                if (cmd == 1)
                {
                    var rng = new System.Random(reader.ReadInt32());
                    foreach (var a in arenas) a.Reset(rng);
                    if(watch) {episode++; marker.position=focus.Goal;}
                    Physics.SyncTransforms();
                    step = 0;
                }
                else if (cmd == 2 && step < Horizon)
                {
                    foreach (var a in arenas) a.Apply(reader);
                    for (int k=0;k<Repeat;k++) Physics.Simulate(Time.fixedDeltaTime);
                    foreach (var a in arenas) a.Score();
                    step++;
                }
                else throw new Exception("Invalid PPO step");
                foreach (var a in arenas) a.Send(w,step);
                w.Flush();
                if(watch)
                {
                    frame=step;
                    if (indicator)
                    {
                        indicator.MatchOrientation(agents[0].body);
                        var dir=focus.Goal-indicator.transform.position;
                        dir.y=0;
                        if(dir.sqrMagnitude>0.0001f) indicator.transform.rotation=Quaternion.LookRotation(dir);
                    }
                    if(step==Horizon && capture!=null)
                        SaveCamera();
                    yield return new WaitForSecondsRealtime(step==Horizon ? 1.8f : step==0 ? 0.8f : Repeat*Time.fixedDeltaTime);
                }
            }
            Debug.Log("PPO clean shutdown");
    }
}
