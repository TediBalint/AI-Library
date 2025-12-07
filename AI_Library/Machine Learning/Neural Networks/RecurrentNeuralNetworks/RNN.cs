using AI_Library.Machine_Learning.Neural_Networks.Engine;
using AI_Library.Machine_Learning.Neural_Networks.Layers;
using AI_Library.Utils;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection.Emit;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Machine_Learning.Neural_Networks.RecurrentNeuralNetworks
{
	public class RNN : Model
	{
		private LinearLayer Wx;
		private LinearLayer Wh;
		private Tanh activation;

		public RNN(int in_features, int hidden_features)
		{
			Wx = new LinearLayer(in_features, hidden_features);
			Wh = new LinearLayer(hidden_features, hidden_features);
			activation = new Tanh();
			param_layers = [Wx, Wh, activation];
		}

		public (List<Value>, List<Value>) Forward(List<Value> x, List<Value> h_prev)
		{
			List<Value> x_proj = Wx.Forward(x);
			List<Value> h_proj = Wh.Forward(h_prev);
			List<Value> sum = x_proj.Add(h_proj);
			return (activation.Forward(sum), h_proj);
		}
	}

}
