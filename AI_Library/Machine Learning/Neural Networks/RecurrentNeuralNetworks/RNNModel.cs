using AI_Library.Machine_Learning.Neural_Networks.Engine;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Machine_Learning.Neural_Networks.RecurrentNeuralNetworks
{
	public abstract class RNNModel : Model
	{
		public abstract (List<Value>, List<List<Value>>) Forward(List<Value> x, List<List<Value>> hidden_state);
	}
}
