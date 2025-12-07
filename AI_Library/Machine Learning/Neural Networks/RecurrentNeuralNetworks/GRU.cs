using AI_Library.Machine_Learning.Neural_Networks.Engine;
using AI_Library.Machine_Learning.Neural_Networks.Layers;
using AI_Library.Utils;

namespace AI_Library.Machine_Learning.Neural_Networks.RecurrentNeuralNetworks
{
	public class GRU : Model
	{
		private LinearLayer Wr;
		private LinearLayer Wz;
		private LinearLayer Wh;
		private int hidden_size;

		public GRU(int in_features, int _hidden_size)
		{
			hidden_size = _hidden_size;
			Wr = new LinearLayer(in_features + hidden_size, hidden_size);
			Wz = new LinearLayer(in_features + hidden_size, hidden_size);
			Wh = new LinearLayer(in_features + hidden_size, hidden_size);
			param_layers = [Wr, Wz, Wh];
		}

		public List<Value> Forward(List<Value> x, List<Value> h_prev)
		{
			List<Value> concated = Functional.Concat(x, h_prev); // (in_features + hidden_features)
			List<Value> rt = Functional.Sigmoid(Wr.Forward(concated)); // (hidden_features)
			List<Value> zt = Functional.Sigmoid(Wz.Forward(concated)); // (hidden_fetures)
			rt = Functional.Mul(rt, h_prev); // (hidden_features)
			List<Value> _ht = Functional.Tanh(Wh.Forward(Functional.Concat(rt, x))); // (hidden_features)
			List<Value> ht = Functional.Mul(h_prev, Functional.Sub([.. Enumerable.Repeat(1, hidden_size)], zt)).Add(Functional.Mul(zt, _ht)); // (hidden features)
			return ht;
		}
	}
}
