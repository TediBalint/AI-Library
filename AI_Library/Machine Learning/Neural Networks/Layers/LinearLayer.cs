using AI_Library.Machine_Learning.Neural_Networks.Engine;
using AI_Library.Utils;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Machine_Learning.Neural_Networks.Layers
{
	public class LinearLayer : ILayer
	{
		private List<Neuron> neurons;
		public LinearLayer(int inputs, int outputs, Func<Value, Value>?activation = null, WeightInitMode weightInitMode = WeightInitMode.Kaiming)
		{
			neurons = new List<Neuron>(outputs);
			for (int i = 0; i < outputs; i++) neurons.Add(new Neuron(inputs, activation, weightInitMode));
		}
		public List<Value> Forward(List<Value> x)
		{
			List<Value> outs = new List<Value>(x.Count);
			foreach (Neuron neuron in neurons) outs.Add(neuron.Forward(x));
			return outs;
		}
		public List<Value> Parameters()
		{
			List<Value> parameters = new List<Value>();
			foreach (Neuron neuron in neurons) parameters.AddRange(neuron.Parameters());
			return parameters;
		}
	}
}
