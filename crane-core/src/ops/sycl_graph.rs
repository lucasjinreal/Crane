//! Replay fixed-shape SYCL inference as a recorded graph, with explicitly
//! owned mutable inputs: the SYCL counterpart of [`super::cuda_graph`], with
//! the same contract. Everything submitted to the device's queue while the
//! closure runs (candle's kernels and Crane's own, which share the queue) is
//! recorded, and a replay is one submission instead of one per kernel.
use candle_core::sycl_backend::k::Graph;
use candle_core::{Result, Tensor, Var};

pub struct GraphPlan {
    inputs: Vec<Var>,
    outputs: Vec<Tensor>,
    graph: Option<Graph>,
}

impl GraphPlan {
    /// Warm kernels and lazily built state, record, finalize, and run once to
    /// initialize the outputs.
    ///
    /// # Safety
    /// External allocations referenced by `forward` (for example model
    /// weights) must outlive this plan. Captured operations must not depend
    /// on host input values: an upload replays what the host held at capture,
    /// and a download fails the capture. Mutable inputs are owned by the plan;
    /// replay returns independent copies.
    pub unsafe fn capture<F>(inputs: &[&Tensor], mut forward: F) -> Result<Self>
    where
        F: FnMut(&[Tensor]) -> Result<Vec<Tensor>>,
    {
        if inputs.is_empty()
            || !inputs[0].device().is_sycl()
            || inputs
                .iter()
                .any(|x| !x.device().same_device(inputs[0].device()))
        {
            candle_core::bail!("SYCL graph inputs must share one device");
        }
        let queue = inputs[0].device().as_sycl_device()?.queue().clone();
        let variables = inputs
            .iter()
            .map(|x| {
                let variable = Var::zeros(x.shape().clone(), x.dtype(), x.device())?;
                variable.set(x)?;
                Ok(variable)
            })
            .collect::<Result<Vec<_>>>()?;
        let values = variables.iter().map(|x| x.detach()).collect::<Vec<_>>();
        for _ in 0..2 {
            let _ = forward(&values)?;
        }
        queue.begin_capture().map_err(candle_core::Error::wrap)?;
        let outputs = forward(&values);
        // End the recording even when the closure failed.
        let graph = queue
            .end_capture(outputs.is_ok())
            .map_err(candle_core::Error::wrap);
        let outputs = outputs?;
        let graph = graph?.ok_or_else(|| candle_core::Error::Msg("empty SYCL graph".into()))?;
        graph.launch().map_err(candle_core::Error::wrap)?;
        queue.synchronize().map_err(candle_core::Error::wrap)?;
        Ok(Self {
            inputs: variables,
            outputs,
            graph: Some(graph),
        })
    }

    pub fn matches(&self, inputs: &[&Tensor]) -> bool {
        inputs.len() == self.inputs.len()
            && self.inputs.iter().zip(inputs).all(|(a, b)| {
                a.dims() == b.dims() && a.dtype() == b.dtype() && a.device().same_device(b.device())
            })
    }

    pub fn replay(&mut self, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
        if !self.matches(inputs) {
            candle_core::bail!("SYCL graph input signature changed");
        }
        for (dst, src) in self.inputs.iter().zip(inputs) {
            dst.set(src)?;
        }
        self.graph
            .as_ref()
            .expect("live SYCL graph")
            .launch()
            .map_err(candle_core::Error::wrap)?;
        // The queue is in order, so these copies read this launch's outputs
        // and the next launch cannot overwrite them first.
        self.outputs.iter().map(Tensor::copy).collect()
    }
}

impl Drop for GraphPlan {
    fn drop(&mut self) {
        // The graph synchronizes on drop, before the buffers it uses go back.
        self.graph.take();
    }
}
