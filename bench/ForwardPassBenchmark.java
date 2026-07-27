import miPhysics.Engine.*;
import java.util.*;

/**
 * Standalone forward-pass throughput benchmark for the REAL SonoBox
 * physics engine (SonoBox.jar's phy3DModel/Driver3D/InteractionConstants +
 * miPhysics.jar's PhysicsContext/Mass3D/etc.) -- no Processing sketch, no
 * OSC, no JavaSound audio callback, just the physics computation itself.
 *
 * Answers: "architecture loaded, only excitation sent" forward-pass speed,
 * for direct comparison against sonify_core/src/spring_mass_parity's numpy
 * (processing_model.py) and JAX (processing_model_jax.py) reimplementations
 * -- all three benchmarked on the identical topology (5x60 grid,
 * SECOND-interaction type -- the real injection_000 default) and step
 * count, so steps/s is directly comparable across all three.
 *
 * Result as of 2026-07-27 (this machine): real Java engine ~157,500
 * steps/s (6.35 us/step) vs. JAX/GPU ~80,800 steps/s (12.4 us/step) vs.
 * numpy ~11,600 steps/s (86.1 us/step) -- the real engine wins on raw
 * forward-pass throughput. The physics recursion is inherently sequential
 * (step n+1 depends on step n) and small per step (300 nodes, 771
 * springs), so it doesn't give a GPU enough parallel work to amortize
 * kernel-dispatch overhead; a JIT-compiled native loop over a
 * cache-resident working set wins instead. JAX's actual advantage is
 * differentiability (this engine can't be backpropagated through), not
 * forward-pass speed -- see spring_mass_synthesis/fit_real_topology.py.
 *
 * Excitation here is a simplified synthetic periodic pulse (not
 * real_config.py's exact extracted event schedule) -- irrelevant for raw
 * throughput, since the recursion does the same arithmetic per step
 * regardless of whether that step's force happens to be zero or not.
 * Force is applied via direct Driver3D.applyFrc() calls, the exact
 * mechanism the real OSC handlers use (see processing_sonobox/ocs.pde,
 * the "/multipleToggle" case) -- not routed through OSC/networking, so
 * this measures pure physics-computation cost.
 *
 * Uniform M/K/C (matching a bare-boot config, not real_config.py's real
 * per-node/per-spring values) -- also irrelevant for raw throughput; the
 * recursion's arithmetic op count doesn't depend on whether K/C are
 * uniform or vary per element.
 *
 * Lives at the repo top level, NOT inside processing_sonobox/ -- Processing
 * auto-scans every .java file in a sketch folder (including subfolders) as
 * a sketch tab, so a stray standalone benchmark class in there breaks the
 * real sketch's build/export ("class cannot have the same name as your
 * sketch" and unresolved miPhysics.Engine symbols, since Processing's
 * sketch-level compiler doesn't see the exported jars' classpath).
 *
 * Build & run: see run_bench.sh in this directory (points at the exported
 * SonoBox.jar + miPhysics.jar under processing_sonobox/linux-amd64/lib/).
 */
public class ForwardPassBenchmark {
    public static void main(String[] args) throws Exception {
        int dimX = 5, dimY = 60, dimZ = 1;
        double dist = 3.2;
        double mass = 96.15, stiffness = 1.4, damping = 0.01;
        double friction = 0.08;

        PhysicsContext phys = new PhysicsContext(44100);
        phys.setGlobalFriction(friction);

        phy3DModel model = new phy3DModel("Bench3D", phys.getGlobalMedium());
        model.setDim(dimX, dimY, dimZ, 1);
        model.setGeometry(dist);
        model.setParams(mass, stiffness, damping);
        model.setMassRadius(0.2);
        model.setModelType("3D");
        model.setInteractionType(InteractionConstants.InteractionType.SECOND);
        model.generate();
        phys.mdl().addPhyModel(model);

        List<String> driverNames = new ArrayList<>();
        for (int j = 0; j < dimY; j++) driverNames.add("m_2_" + j + "_0");
        ArrayList<Driver3D> drivers = model.addDrivers(driverNames);

        List<String> listenerNames = Arrays.asList("m_3_59_0", "m_1_59_0");
        model.addListeners(listenerNames);

        phys.init();

        int nSteps = args.length > 0 ? Integer.parseInt(args[0]) : 1_960_686;  // default matches the real injection_000 session length
        int fEvery = 2000;  // roughly matches the real ~978-event spacing over that many steps
        double amp = 5.0;

        // warmup: let the JVM's JIT compile the hot loop before timing,
        // analogous to reporting post-compile numbers for JAX too.
        int warmupSteps = Math.min(200_000, nSteps / 2);
        for (int s = 0; s < warmupSteps; s++) {
            if (s % fEvery == 0) for (Driver3D d : drivers) d.applyFrc(0, amp, 0);
            phys.computeSingleStep();
        }

        long t0 = System.nanoTime();
        for (int s = 0; s < nSteps; s++) {
            if (s % fEvery == 0) for (Driver3D d : drivers) d.applyFrc(0, amp, 0);
            phys.computeSingleStep();
        }
        long t1 = System.nanoTime();
        double secs = (t1 - t0) / 1e9;
        System.out.printf("steps=%d  time=%.3fs  steps/s=%.0f  us/step=%.3f%n",
                nSteps, secs, nSteps / secs, secs / nSteps * 1e6);
    }
}
